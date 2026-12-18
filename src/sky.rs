//! Time of day and weather: sky colours, sun/moon/stars, cloud tint and the
//! sky-light factor of Mojang's `LightTexture`, following the vanilla 1.21 client
//! (`ClientLevel.getSkyDarken`, `getSkyColor`, `getCloudColor`, `FogRenderer`).
//!
//! A request without `timeOfDay` and with clear weather keeps the exact
//! pre-0.6 look: [`Environment::sky`] returns [`Sky::LEGACY`] for it.

use std::f64::consts::{PI, TAU};

use serde::{Deserialize, Deserializer, Serialize};

use crate::renderer::Rgb;

/// Ticks in one Minecraft day.
pub const DAY_TICKS: f64 = 24000.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Weather {
    #[default]
    Clear,
    Rain,
    Thunder,
}

fn null_default<'de, D, T>(de: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(de)?.unwrap_or_default())
}

/// Per-shot world state requested next to the camera (`timeOfDay`, `weather`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Environment {
    /// Minecraft day ticks (0 sunrise, 6000 noon, 12000 sunset, 18000 midnight);
    /// values wrap modulo 24000. `None` keeps the legacy daytime sky without sun.
    #[serde(default, rename = "timeOfDay", skip_serializing_if = "Option::is_none")]
    pub time_of_day: Option<f64>,
    #[serde(default, deserialize_with = "null_default")]
    pub weather: Weather,
}

/// `LevelData.getHorizonHeight` of a normal world.
const HORIZON_HEIGHT: f64 = 63.0;

/// Resolved sky parameters for one render.
#[derive(Debug, Clone, Copy)]
pub struct Sky {
    pub(crate) zenith: Rgb,
    pub(crate) horizon: Rgb,
    /// Multiplier for the below-horizon colour (follows the horizon brightness).
    pub(crate) void_mul: Rgb,
    pub(crate) cloud_tint: Rgb,
    /// `LightTexture` sky-light factor and colour.
    pub(crate) light_scale: f32,
    pub(crate) light_tint: Rgb,
    /// Sun/moon/stars/sunrise glow; absent for the legacy sky.
    bodies: Option<Bodies>,
}

#[derive(Debug, Clone, Copy)]
struct Bodies {
    /// Celestial rotation (radians) around Z.
    theta: f64,
    /// Sun and moon opacity: rain hides them.
    body_alpha: f32,
    star_alpha: f32,
    glow: Option<Glow>,
}

#[derive(Debug, Clone, Copy)]
struct Glow {
    color: Rgb,
    alpha: f32,
    /// Horizontal direction of the sun (unit XZ).
    dir: (f64, f64),
}

impl Sky {
    /// Exact v0.5.0 look: daytime plains sky, no sun, white clouds, full sky light.
    pub const LEGACY: Self = Self {
        zenith: Rgb::new(0.471, 0.655, 1.000),
        horizon: Rgb::new(0.753, 0.847, 1.000),
        void_mul: Rgb::new(1.0, 1.0, 1.0),
        cloud_tint: Rgb::new(1.0, 1.0, 1.0),
        light_scale: 1.0,
        light_tint: Rgb::new(1.0, 1.0, 1.0),
        bodies: None,
    };

    pub(crate) fn is_legacy(&self) -> bool {
        self.bodies.is_none() && self.light_scale == 1.0
    }
}

/// Vanilla `DimensionType.timeOfDay`: the celestial angle in turns (0 = noon).
#[must_use]
pub fn celestial_angle(ticks: f64) -> f64 {
    let d = (ticks / DAY_TICKS - 0.25).rem_euclid(1.0);
    let e = 0.5 - (d * PI).cos() / 2.0;
    (d * 2.0 + e) / 3.0
}

fn luma(c: Rgb) -> f32 {
    c.r * 0.3 + c.g * 0.59 + c.b * 0.11
}

fn mul(c: Rgb, r: f32, g: f32, b: f32) -> Rgb {
    Rgb::new(c.r * r, c.g * g, c.b * b)
}

impl Environment {
    /// Resolves the request. Non-finite times fall back to the legacy sky.
    #[must_use]
    pub fn sky(&self) -> Sky {
        let ticks = self.time_of_day.filter(|t| t.is_finite());
        if ticks.is_none() && self.weather == Weather::Clear {
            return Sky::LEGACY;
        }
        let ticks = ticks.map_or(6000.0, |t| t.rem_euclid(DAY_TICKS));
        let rain = if self.weather == Weather::Clear {
            0.0f32
        } else {
            1.0
        };
        let thunder = if self.weather == Weather::Thunder {
            1.0f32
        } else {
            0.0
        };

        let a = celestial_angle(ticks);
        let cos = (a * TAU).cos() as f32;

        // Sky colour at the zenith.
        let sky_k = (cos * 2.0 + 0.5).clamp(0.0, 1.0);
        let mut zenith = mul(Sky::LEGACY.zenith, sky_k, sky_k, sky_k);
        if rain > 0.0 {
            let m = luma(zenith) * 0.6;
            let n = 1.0 - rain * 0.75;
            zenith = Rgb::new(
                zenith.r * n + m * (1.0 - n),
                zenith.g * n + m * (1.0 - n),
                zenith.b * n + m * (1.0 - n),
            );
        }
        if thunder > 0.0 {
            let m = luma(zenith) * 0.2;
            let n = 1.0 - thunder * 0.75;
            zenith = Rgb::new(
                zenith.r * n + m * (1.0 - n),
                zenith.g * n + m * (1.0 - n),
                zenith.b * n + m * (1.0 - n),
            );
        }

        // Fog/horizon colour (`getBrightnessDependentFogColor` and rain fog).
        let fog_k = (cos * 2.0 + 2.0).clamp(0.0, 1.0);
        let (fr, fb) = (fog_k * 0.94 + 0.06, fog_k * 0.91 + 0.09);
        let (mut hr, mut hg, mut hb) = (fr, fr, fb);
        if rain > 0.0 {
            let (m, n) = (1.0 - rain * 0.5, 1.0 - rain * 0.4);
            hr *= m;
            hg *= m;
            hb *= n;
        }
        if thunder > 0.0 {
            let p = 1.0 - thunder * 0.5;
            hr *= p;
            hg *= p;
            hb *= p;
        }
        let void_mul = Rgb::new(hr, hg, hb);
        let horizon = mul(Sky::LEGACY.horizon, hr, hg, hb);

        // Clouds (`getCloudColor`).
        let cloud_k = (cos * 2.0 + 0.5).clamp(0.0, 1.0);
        let mut cloud = Rgb::new(
            cloud_k * 0.9 + 0.1,
            cloud_k * 0.9 + 0.1,
            cloud_k * 0.85 + 0.15,
        );
        if rain > 0.0 {
            let m = luma(cloud) * 0.6;
            let n = 1.0 - rain * 0.95;
            cloud = Rgb::new(
                cloud.r * n + m * (1.0 - n),
                cloud.g * n + m * (1.0 - n),
                cloud.b * n + m * (1.0 - n),
            );
        }
        if thunder > 0.0 {
            let m = luma(cloud) * 0.2;
            let n = 1.0 - thunder * 0.95;
            cloud = Rgb::new(
                cloud.r * n + m * (1.0 - n),
                cloud.g * n + m * (1.0 - n),
                cloud.b * n + m * (1.0 - n),
            );
        }

        // `ClientLevel.getSkyDarken` is the brightness of the sky light.
        let mut dark = (1.0 - (cos * 2.0 + 0.2)).clamp(0.0, 1.0);
        dark = 1.0 - dark;
        dark *= 1.0 - rain * 5.0 / 16.0;
        dark *= 1.0 - thunder * 5.0 / 16.0;
        let f = dark * 0.8 + 0.2;
        let tint = f + (1.0 - f) * 0.35;

        let theta = a * TAU;
        let sun = [-theta.sin(), theta.cos(), 0.0];
        let star = {
            let s = (1.0 - (cos * 2.0 + 0.25)).clamp(0.0, 1.0);
            s * s * 0.5
        };
        // Sunrise/sunset glow (`DimensionSpecialEffects.getSunriseColor`).
        let glow = (-0.4..=0.4).contains(&cos).then(|| {
            let i = cos / 0.4 * 0.5 + 0.5;
            let j = 1.0 - (1.0 - (i * std::f32::consts::PI).sin()) * 0.99;
            Glow {
                color: Rgb::new(i * 0.3 + 0.7, i * i * 0.7 + 0.2, 0.2),
                alpha: j * j * (1.0 - rain),
                dir: (sun[0].signum(), 0.0),
            }
        });

        Sky {
            zenith,
            horizon,
            void_mul,
            cloud_tint: cloud,
            light_scale: f * 0.95 + 0.05,
            light_tint: Rgb::new(tint, tint, 1.0),
            bodies: Some(Bodies {
                theta,
                body_alpha: 1.0 - rain,
                star_alpha: star * (1.0 - rain),
                glow,
            }),
        }
    }
}

impl Sky {
    /// Sky colour toward `(dx, dy, dz)` below the clouds: gradient, sunrise glow,
    /// stars, then sun and moon.
    /// Vanilla `FogRenderer.setupColor`: the horizon fog takes on the sky
    /// colour as the render distance (`view`, blocks) shrinks.
    pub(crate) fn fog_color(&self, view: f64) -> Rgb {
        let chunks = (view / 16.0).clamp(2.0, 32.0);
        let f = 1.0 - (0.25 + 0.75 * chunks / 32.0).powf(0.25);
        self.horizon.lerp(self.zenith, f as f32)
    }

    /// Sky colour toward a unit direction, as the client draws it: the sky
    /// disc 16 blocks above the eye, fogged into [`Sky::fog_color`] over the
    /// render distance `view` (smoothstep from the eye), and fog colour at
    /// and below the horizon. Only an eye below the horizon height (y 63)
    /// sees the dark void disc below it.
    pub(crate) fn base(&self, dx: f64, dy: f64, dz: f64, view: f64, eye_y: f64) -> Rgb {
        let fog = self.fog_color(view);
        let mut c = if dy > 1e-6 {
            // Distance to the disc point the ray crosses: per-vertex fog on
            // the disc interpolates to about its horizontal radius.
            let r = 16.0 * (dx * dx + dz * dz).sqrt() / dy;
            let d = ((r * r + 256.0).sqrt() / view).clamp(0.0, 1.0) as f32;
            self.zenith.lerp(fog, d * d * (3.0 - 2.0 * d))
        } else {
            fog
        };
        if dy < 0.0 && eye_y < HORIZON_HEIGHT {
            let d = (-dy * 2.5).clamp(0.0, 1.0) as f32;
            let void_col = mul(
                Rgb::new(0.55, 0.68, 0.88),
                self.void_mul.r,
                self.void_mul.g,
                self.void_mul.b,
            );
            c = c.lerp(void_col, d * 0.65);
        }
        let Some(b) = &self.bodies else {
            return c;
        };
        if let Some(g) = &b.glow {
            let w = g.weight(dx, dy, dz);
            if w > 0.0 {
                c = c.lerp(g.color, w);
            }
        }
        if dy <= 0.0 {
            return c;
        }
        // Sky frame: the sun sits at +Y, the moon at -Y.
        let (s, co) = b.theta.sin_cos();
        let (px, py, pz) = (dx * co + dy * s, -dx * s + dy * co, dz);
        if b.star_alpha > 0.0
            && let Some(v) = star_at(px, py, pz)
        {
            let k = (b.star_alpha * 2.0 * v).min(0.9);
            c = c.lerp(Rgb::new(1.0, 1.0, 1.0), k);
        }
        if b.body_alpha > 0.0 {
            // Vanilla quads: sun 30 and moon 20 blocks wide at distance 100.
            if py > 0.0 {
                let (u, v) = (pz / py, px / py);
                if u.abs() < 0.15 && v.abs() < 0.15 {
                    // Additive blend, soft rim.
                    let rim = ((0.15 - u.abs().max(v.abs())) / 0.012).clamp(0.0, 1.0) as f32;
                    let k = rim * b.body_alpha;
                    c = Rgb::new(
                        (c.r + 1.0 * k).min(1.0),
                        (c.g + 0.97 * k).min(1.0),
                        (c.b + 0.78 * k).min(1.0),
                    );
                }
            } else if py < 0.0 {
                let (u, v) = (pz / -py, px / -py);
                if u.abs() < 0.1 && v.abs() < 0.1 {
                    let rim = ((0.1 - u.abs().max(v.abs())) / 0.01).clamp(0.0, 1.0) as f32;
                    let crater = moon_surface(u, v);
                    let m = Rgb::new(0.86 * crater, 0.89 * crater, 0.95 * crater);
                    c = c.lerp(m, rim * b.body_alpha);
                }
            }
        }
        c
    }
}

impl Glow {
    /// Blend weight of the sunrise colour for a view ray: a lobe around the
    /// horizon point below the sun, fading with elevation and azimuth.
    fn weight(&self, dx: f64, dy: f64, dz: f64) -> f32 {
        let horiz = (dx * dx + dz * dz).sqrt();
        if horiz < 1e-6 {
            return 0.0;
        }
        let cos_az = (dx * self.dir.0) / horiz;
        let az = cos_az.clamp(-1.0, 1.0).acos();
        let elev = dy.abs().atan2(horiz);
        let fa = (1.0 - az / 1.2).clamp(0.0, 1.0);
        let fe = (1.0 - elev / 0.6).clamp(0.0, 1.0);
        (fa * fa * fe * fe) as f32 * self.alpha
    }
}

fn hash3(a: i32, b: i32, c: i32) -> u32 {
    let mut h = (a as u32).wrapping_mul(374_761_393)
        ^ (b as u32).wrapping_mul(668_265_263)
        ^ (c as u32).wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

/// Brightness of a star at the sky-frame direction, `None` between stars.
fn star_at(px: f64, py: f64, pz: f64) -> Option<f32> {
    const CELL: f64 = 0.0095; // radians, about 0.55 degrees
    const RADIUS: f64 = 0.0023;
    let lat = py.clamp(-1.0, 1.0).asin();
    let lat_i = (lat / CELL).floor();
    let lat_c = (lat_i + 0.5) * CELL;
    let ring = ((TAU * lat_c.cos() / CELL).floor() as i32).max(1);
    let lon = pz.atan2(px).rem_euclid(TAU) / TAU;
    let lon_f = lon * f64::from(ring);
    let lon_i = lon_f.floor();
    let h = hash3(lat_i as i32, lon_i as i32, 7);
    if h % 100 >= 2 {
        return None;
    }
    let cu = 0.25 + f64::from((h >> 8) & 255) / 255.0 * 0.5;
    let cv = 0.25 + f64::from((h >> 16) & 255) / 255.0 * 0.5;
    let dlat = (lat / CELL - lat_i - cu) * CELL;
    let dlon = (lon_f - lon_i - cv) / f64::from(ring) * TAU * lat.cos();
    if dlat * dlat + dlon * dlon > RADIUS * RADIUS {
        return None;
    }
    Some(0.6 + 0.4 * ((h >> 24) & 255) as f32 / 255.0)
}

/// Dim crater patches on the moon disc, `u`,`v` in `[-0.1, 0.1]`.
fn moon_surface(u: f64, v: f64) -> f32 {
    let cu = ((u + 0.1) / 0.2 * 6.0).floor() as i32;
    let cv = ((v + 0.1) / 0.2 * 6.0).floor() as i32;
    let h = hash3(cu, cv, 31);
    if h.is_multiple_of(5) { 0.74 } else { 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn celestial_angle_matches_the_client() {
        let close = |a: f64, b: f64| (a - b).abs() < 1e-4;
        assert!(close(celestial_angle(6000.0), 0.0));
        assert!(close(celestial_angle(18000.0), 0.5));
        assert!(close(celestial_angle(0.0), 0.7845));
        assert!(close(celestial_angle(12000.0), 0.2155));
    }

    #[test]
    fn omitted_time_and_clear_weather_is_the_legacy_sky() {
        assert!(Environment::default().sky().is_legacy());
        let nan = Environment {
            time_of_day: Some(f64::NAN),
            weather: Weather::Clear,
        };
        assert!(nan.sky().is_legacy());
        let noon = Environment {
            time_of_day: Some(6000.0),
            weather: Weather::Clear,
        };
        assert!(!noon.sky().is_legacy());
    }

    #[test]
    fn sky_light_factor_matches_get_sky_darken() {
        let scale = |t: f64, weather| {
            Environment {
                time_of_day: Some(t),
                weather,
            }
            .sky()
            .light_scale
        };
        assert!((scale(6000.0, Weather::Clear) - 1.0).abs() < 1e-6);
        assert!((scale(18000.0, Weather::Clear) - 0.24).abs() < 1e-6);
        // 1 - 5/16 for rain, squared for thunder, then 0.8x + 0.2.
        let rain = (0.6875 * 0.8 + 0.2) * 0.95 + 0.05;
        assert!((scale(6000.0, Weather::Rain) - rain).abs() < 1e-5);
        assert!(scale(6000.0, Weather::Thunder) < scale(6000.0, Weather::Rain));
    }

    /// The 1.21.1 client (Sodium, no shaders) at noon, measured on its
    /// frames: horizon fog (179, 207, 255) at 8 chunks, the plain fog colour
    /// at 32, and the sky colour toward the zenith.
    #[test]
    fn fog_and_sky_follow_the_render_distance_like_the_client() {
        let rgb = |c: Rgb| [c.r, c.g, c.b].map(|v| (v * 255.0).round() as i32);
        let near = rgb(Sky::LEGACY.fog_color(128.0));
        assert!(
            (near[0] - 179).abs() <= 2 && (near[1] - 207).abs() <= 2,
            "{near:?}"
        );
        assert_eq!(rgb(Sky::LEGACY.fog_color(512.0)), rgb(Sky::LEGACY.horizon));
        let up = rgb(Sky::LEGACY.base(0.0, 1.0, 0.0, 512.0, 100.0));
        assert!(
            (up[0] - 120).abs() <= 2 && (up[1] - 167).abs() <= 2,
            "{up:?}"
        );
        assert_eq!(
            rgb(Sky::LEGACY.base(1.0, 0.0, 0.0, 192.0, 100.0)),
            rgb(Sky::LEGACY.fog_color(192.0))
        );
    }
}
