//! How two surfaces compete for a pixel: exactly, or with the rounding of the game's depth buffer.

use serde::Deserialize;

const NEAR: f32 = 0.05;
const EXACT_NEAR: f32 = 0.02;
const BLOCKS_PER_CHUNK: u32 = 16;
const FAR_OVER_VIEW: u32 = 4;
/// Vertices of faces in one plane differ by less in `f32`.
const SAME_PLANE: f32 = 1.0 - 1e-6;
const STEPS: f64 = ((1 << 24) - 1) as f64;

/// View-space scale of `VIEW_OFFSET_Z_LAYERING`, the render layer of worn models.
pub(crate) const WORN_LAYER: f32 = 0.999_755_86;

/// Depth buffer of the 1.21.1 client: the projection of `GameRenderer.getProjectionMatrix`, the
/// `LEQUAL` test and 2^24 steps of depth. The client asks the driver for any depth format, usually
/// 24 bits; TaCZ asks for `DEPTH32F_STENCIL8`, whose steps are the same beyond 0.1 blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GameDepth {
    /// Render distance in chunks; the far plane is four times as far.
    pub view_distance: u32,
}

impl Default for GameDepth {
    fn default() -> Self {
        Self { view_distance: 12 }
    }
}

impl GameDepth {
    pub(crate) fn validate(self) -> Result<(), String> {
        if (2..=32).contains(&self.view_distance) {
            Ok(())
        } else {
            Err("game_depth needs a view_distance of 2..32 chunks".into())
        }
    }

    fn window_depth(self, inverse_z: f32, layer: f32) -> f32 {
        let far = (self.view_distance * BLOCKS_PER_CHUNK * FAR_OVER_VIEW) as f32;
        let z = layer / inverse_z;
        let clip = z * ((far + NEAR) / (far - NEAR)) - 2.0 * far * NEAR / (far - NEAR);
        clip / z * 0.5 + 0.5
    }

    pub(crate) fn plane(
        self,
        x: [f32; 3],
        y: [f32; 3],
        inverse_z: [f32; 3],
        layer: f32,
        painter: Painter,
    ) -> SteppedPlane {
        let depths = inverse_z.map(|iz| f64::from(self.window_depth(iz, layer)) * STEPS);
        SteppedPlane {
            slope: Slope::new(x, y, depths),
            painter,
        }
    }
}

/// How a frame resolves depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum DepthMode {
    /// The nearest surface wins and worn models lie where they are.
    #[default]
    Exact,
    /// The layers and the drawing order of the game without its rounding; of faces in one plane
    /// the later one wins everywhere.
    Unrounded,
    Game(GameDepth),
}

impl DepthMode {
    pub(crate) fn near(self) -> f32 {
        match self {
            Self::Exact => EXACT_NEAR,
            Self::Unrounded | Self::Game(_) => NEAR,
        }
    }
}

/// The drawn piece and its cube a pixel belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Painter {
    pub piece: u16,
    pub cube: u16,
}

impl Painter {
    pub(crate) const NOBODY: Self = Self {
        piece: u16::MAX,
        cube: 0,
    };
}

/// Depth of one triangle as stored in the buffer: more is nearer and an empty pixel is 0.
pub(crate) trait DepthRule {
    fn stored(&self, inverse_z: f32, px: i32, py: i32) -> f32;
    fn wins(&self, own: f32, other: f32) -> bool;
    fn painter(&self) -> Option<Painter>;
}

pub(crate) struct ExactPlane;

impl DepthRule for ExactPlane {
    #[inline(always)]
    fn stored(&self, inverse_z: f32, _: i32, _: i32) -> f32 {
        inverse_z
    }

    #[inline(always)]
    fn wins(&self, own: f32, other: f32) -> bool {
        own > other
    }

    #[inline(always)]
    fn painter(&self) -> Option<Painter> {
        None
    }
}

/// Depth over a triangle, linear over the picture.
#[derive(Clone, Copy)]
struct Slope {
    corner: f64,
    across: f64,
    down: f64,
}

impl Slope {
    fn new(x: [f32; 3], y: [f32; 3], [d0, d1, d2]: [f64; 3]) -> Self {
        let [x0, x1, x2] = x.map(f64::from);
        let [y0, y1, y2] = y.map(f64::from);
        let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        let across = ((d1 - d0) * (y2 - y0) - (d2 - d0) * (y1 - y0)) / area;
        let down = ((d2 - d0) * (x1 - x0) - (d1 - d0) * (x2 - x0)) / area;
        Self {
            corner: d0 + across * (0.5 - x0) + down * (0.5 - y0),
            across,
            down,
        }
    }

    #[inline(always)]
    fn at(&self, px: i32, py: i32) -> f64 {
        self.corner + self.across * f64::from(px) + self.down * f64::from(py)
    }
}

pub(crate) struct UnroundedPlane {
    slope: Slope,
    painter: Painter,
}

impl UnroundedPlane {
    pub(crate) fn new(
        x: [f32; 3],
        y: [f32; 3],
        inverse_z: [f32; 3],
        layer: f32,
        painter: Painter,
    ) -> Self {
        let nearness = inverse_z.map(|iz| f64::from(iz) / f64::from(layer));
        Self {
            slope: Slope::new(x, y, nearness),
            painter,
        }
    }
}

impl DepthRule for UnroundedPlane {
    #[inline(always)]
    fn stored(&self, _: f32, px: i32, py: i32) -> f32 {
        self.slope.at(px, py) as f32
    }

    #[inline(always)]
    fn wins(&self, own: f32, other: f32) -> bool {
        own >= other * SAME_PLANE
    }

    #[inline(always)]
    fn painter(&self) -> Option<Painter> {
        Some(self.painter)
    }
}

pub(crate) struct SteppedPlane {
    slope: Slope,
    painter: Painter,
}

impl DepthRule for SteppedPlane {
    #[inline(always)]
    fn stored(&self, _: f32, px: i32, py: i32) -> f32 {
        let depth = self.slope.at(px, py);
        (STEPS + 1.0 - depth.clamp(0.0, STEPS).round()) as f32
    }

    #[inline(always)]
    fn wins(&self, own: f32, other: f32) -> bool {
        own >= other
    }

    #[inline(always)]
    fn painter(&self) -> Option<Painter> {
        Some(self.painter)
    }
}
