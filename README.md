# Sky

## About

Sky is a Rust crate that renders a window showing two craft flying above a
grassy field, in a simple video-game style -- each craft rendered as a plane,
rocket, balloon, or quadcopter. Rendering is built on
[wgpu](https://docs.rs/wgpu/latest/wgpu/).

![example frame](sky_frame.png)

## How to use

A Rust project pulls in this library and periodically calls `update()` and
`render()` to drive the displayed image. The caller drives the game and updates
locations while this library just renders them to a window for the user to view.

Craft are placed with a `Location`, whose conventions the caller has to match:

```rust
pub struct Location {
    pub x: f64, // x coordinate, meters east
    pub y: f64, // y coordinate, meters north
    pub z: f64, // Altitude, meters
    pub p: f64, // pitch, degrees above level
    pub a: f64, // Azimuth, degrees clockwise from true north AKA 0 deg
    pub r: f64, // roll, degrees, right-wing-down positive
}
```

Each craft is described once, up front:

```rust
let plane = sky::Craft {
    location: Location { y: 80.0, z: 15.0, ..Default::default() },
    metrics: sky::CraftMetrics {
        mass: 1200.0,          // kilograms
        max_thrust: 9_000.0,   // newtons
        drag_coefficient: 0.03,
        cruz_speed: 55.0,      // common level flight speed, meters/second
        rate_of_turn: 18.0,    // degrees per second the craft can turn
    },
    name: "skyhawk".to_string(), // unique name, for logging and display
    style: sky::CraftStyle::Plane, // Plane, Rocket, Balloon, or Quadcopter
    color: "red".to_string(),      // "blue", "red", ..., or "#rrggbb"
    flags: sky::CraftFlags { hud: true, ..Default::default() },
};
```

`CraftFlags` are per-craft visual specializers, passed again on every `update()`
so they can be switched on and off as the scene runs: `autobank` banks the craft
cosmetically into turns, `lock` draws a translucent connector line to the other
craft, and `hud` draws that craft's [heads-up display](#heads-up-display).

Then drive the loop:

```rust
let sky = sky::Sky::new(craft_a, craft_b)?;
loop {
    // ... advance your game state ...
    sky.update(loc_a, CraftFlags::default(), loc_b, CraftFlags::default())?;
    sky.render(camera)?; // Err once the user closes the window
    std::thread::sleep(std::time::Duration::from_millis(16));
}
```

The whole API is five methods:

```rust
impl Sky {
    pub fn new(craft_a: Craft, craft_b: Craft) -> Result<Sky, String>;

    pub fn update(&self,
        craft_a_location: Location, craft_a_flags: CraftFlags,
        craft_b_location: Location, craft_b_flags: CraftFlags) -> Result<(), String>;

    // Sets the camera pose -- until the user takes the camera over; see Controls.
    pub fn render(&self, camera_location: Location) -> Result<(), String>;

    // Drops persistent arrow markers (length `size` meters, `color` like Craft.color)
    // to trace the paths craft took; markers accumulate for the life of the Sky.
    pub fn add_markers(&self,
        positions: Vec<Location>, color: String, size: f64) -> Result<(), String>;

    pub fn is_open(&self) -> bool;
}
```

Run `cargo doc --open` for the full API, field by field. See
[`examples/demo.rs`](examples/demo.rs) for a complete runnable version of the
loop above (`cargo run --example demo`).

## Controls

The user can take over the camera and fly around FPS-style, e.g. after the
simulation has finished driving it. Click the window to capture the mouse:

| Input      | Action                            |
| ---------- | --------------------------------- |
| Left click | Capture the mouse                 |
| `Esc`      | Release the mouse                 |
| Mouse      | Look around                       |
| `W` / `S`  | Forward / back                    |
| `A` / `D`  | Strafe left / right               |
| `Q` / `E`  | Down / up                         |
| Shift      | Move 5x faster (10 -> 50 m/s)     |

Three things worth knowing:

- **`Esc` releases the cursor, and nothing more.** It does not hand the camera
  back to the caller or close the window; click again to re-capture. Once the
  user has taken over, `render()`'s camera is ignored for the life of the
  window -- there is no key that returns control to the simulation.
- **Moving a captured mouse is itself a takeover**, no keypress needed.
- **The fly camera is a chase cam.** It flies relative to craft B's heading, so
  it orbits and yaws with that craft as it turns.

Movement keys are matched by physical position, so on a non-QWERTY layout it is
the `W`/`A`/`S`/`D` *positions* that respond, whatever they are labelled.

## Heads-up display

A craft that sets `CraftFlags::hud` gets a fighter-jet style HUD panel, drawn
translucently in that craft's own color and anchored in a corner of the window
-- craft A top left, craft B top right (to move a panel, edit
`config::HUD_CORNERS` and recompile). The flag is per craft and per frame, so
either panel can be switched on and off as the scene runs. The color is what
says which craft a panel reports; the layout of the two is identical. Each shows
scrolling airspeed and altitude tapes either side of a pitch, roll, azimuth and
range readout.

Altitude, pitch and azimuth come straight from the `Location` passed to
`update()`. Three values do not:

- **Airspeed is derived**, by differencing the craft's position across
  successive `update()` calls -- there is no speed input. It is smoothed, so it
  lags a sharp acceleration by a few tenths of a second, and it reads zero until
  the craft has moved.
- **Roll is the roll that is drawn.** With `autobank` set, the supplied roll is
  discarded in favor of the inferred bank, and the panel reports that inferred
  value, so it always agrees with the picture.
- **Range needs a lock.** A panel's range is the straight-line distance to the
  other craft, and it reads only while *that panel's own* craft sets `lock` --
  the lock is what nominates the other craft as a target. So the two panels
  disagree when only one craft is locked on, even though the beam between them
  is drawn either way. With no lock the range reads `---`.

## Design notes

- **The window renders on a background thread.** `Sky::new` opens the window and
  blocks until the GPU is ready (up to 15 seconds), or returns an `Err` if there
  is no display or compatible GPU. The thread redraws continuously at the display
  refresh rate, so the window stays live even if the caller stalls.
  `update()`/`render()` are non-blocking: they just publish the latest craft
  locations and camera pose for the next frame. The API is fully synchronous --
  no async runtime required.
- **No physics simulation.** Craft are rendered exactly where `update()` puts
  them. `CraftMetrics` only drive visual polish: model scale comes from `mass`,
  engine glow from thrust-to-weight, and the `autobank` flag banks the craft
  cosmetically into turns (bank inferred from the observed azimuth rate, limited
  by `rate_of_turn` and `cruz_speed`). Without the flag, `Location.r` is used
  as given.
- **Coordinates** are ENU: `+x` east, `+y` north, `+z` up, azimuth clockwise
  from north. Positions are `f64` but rendered at `f32` precision -- accurate to
  roughly tens of kilometres from the origin.
- **Nothing may sit below the ground plane** (`z < 0.0`). `update()`, `render()`
  and `add_markers()` clamp such a `z` up to `0.0`, use the clamped value, and
  return an `Err` saying so -- the frame is still drawn. `render_offscreen()`
  returns pixels or an error, so it cannot do both: it rejects the frame instead.
- **One `Sky` per process.** The windowing system allows only one event loop.
- When the user closes the window, `update()`/`render()` return `Err` and
  `is_open()` returns `false`. Dropping the `Sky` closes the window.

## Offscreen rendering

For screenshots and for machines without a display (e.g. CI), one frame can be
rendered straight to pixels -- no window needed:

```rust
let pixels: Vec<u8> = sky::render_offscreen(&craft_a, &craft_b, &camera, 1280, 720)?; // RGBA8
```

HUD panels are drawn here too, for any craft that sets the flag. A single frame
has no motion behind it, though, so airspeed reads zero and an `autobank` craft
has no turn to bank into -- its roll reads `+0.0` rather than the roll in
`location`.

`cargo run --example headless` writes such a frame to `sky_frame.png`
(optionally with a camera override: `-- x y z pitch azimuth roll`).

## Development

```sh
cargo test                     # unit tests + a GPU integration test (skips without a GPU)
cargo run --example headless   # render one frame to sky_frame.png without a window
cargo run --example demo       # open the window (requires a desktop session)
cargo doc --open               # the full API reference
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. This is a personal, experimental
project -- see [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR.
