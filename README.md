# Sky


## About

This project is a rust crate/library that renders a window showing two objects flying in the sky above a surface.
The surface just looks like a grassy field or planes, similar to a video game style.
The objects flying just look like basic model planes or rockets in a similar video game style.
The simplest option is the objects are just 3D elongated triangles.

The image window is rendered by Rust crate [WGPU](https://docs.rs/wgpu/latest/wgpu/).

This project targets local desktops running in Linux with Nvidia GPU's.

![example frame](sky/sky_frame.png)

## How to use

The library lives in [`sky/`](sky/). It provides a basic API around these types:

```rust
pub struct Location {
    pub x: f64, // x coordinate, meters east
    pub y: f64, // y coordinate, meters north
    pub z: f64, // Altitude, meters
    pub p: f64, // pitch, degrees above level
    pub a: f64, // Azimuth, degrees clockwise from true north AKA 0 deg
    pub r: f64, // roll, degrees, right-wing-down positive
}

pub struct CraftMetrics {
    pub mass: f64,             // kilograms
    pub max_thrust: f64,       // newtons
    pub drag_coefficient: f64,
    pub cruz_speed: f64,       // Common level flight speed meters/second
    pub rate_of_turn: f64,     // degrees per second the craft can turn
}

pub struct Craft {
    pub location: Location,     // The initial location of the craft
    pub metrics: CraftMetrics,
    pub name: String,  // A unique name to assign the object for logging and display
    pub style: String, // The style to render the object: "rocket", "plane", or anything else for a plain elongated triangle
    pub color: String, // The color to render the object: "blue", "red", ..., or "#rrggbb"
    pub flags: String, // Comma-separated visual specializers; currently "autobank"
}
```

```rust
impl Sky {
    pub fn new(craft_a: Craft, craft_b: Craft) -> Result<Sky, String>;

    pub fn update(&self,
        craft_a_location: Location, craft_a_flags: String,
        craft_b_location: Location, craft_b_flags: String) -> Result<(), String>;

    pub fn render(&self, camera_location: Location) -> Result<(), String>;

    pub fn is_open(&self) -> bool;
}
```

A rust project pulls in this library and periodically calls `update()` and
`render()` to drive the displayed image. The caller drives the game and updates
locations while this library just renders them to a window for the user to view:

```rust
let sky = sky::Sky::new(craft_a, craft_b)?;
loop {
    // ... advance your game state ...
    sky.update(loc_a, String::new(), loc_b, String::new())?;
    sky.render(camera)?; // Err once the user closes the window
    std::thread::sleep(std::time::Duration::from_millis(16));
}
```

See [`sky/examples/demo.rs`](sky/examples/demo.rs) for a complete runnable
version of the loop above (`cargo run --example demo`).

### Design notes

- **The window renders on a background thread.** `Sky::new` opens the window and
  blocks until the GPU is ready (or returns an `Err` if there is no display or
  compatible GPU). The thread redraws continuously at the display refresh rate,
  so the window stays live even if the caller stalls. `update()`/`render()` are
  non-blocking: they just publish the latest craft locations and camera pose for
  the next frame. The API is fully synchronous — no async runtime required.
- **No physics simulation.** Craft are rendered exactly where `update()` puts
  them. `CraftMetrics` only drive visual polish: model scale comes from `mass`,
  engine glow from thrust-to-weight, and the `"autobank"` flag banks the craft
  cosmetically into turns (bank inferred from the observed azimuth rate, limited
  by `rate_of_turn` and `cruz_speed`). Without the flag, `Location.r` is used
  as given.
- **Coordinates** are ENU: `+x` east, `+y` north, `+z` up, azimuth clockwise
  from north. Positions are `f64` but rendered at `f32` precision — accurate to
  roughly tens of kilometres from the origin.
- **One `Sky` per process.** The windowing system allows only one event loop.
- When the user closes the window, `update()`/`render()` return `Err` and
  `is_open()` returns `false`. Dropping the `Sky` closes the window.

### Offscreen rendering

For screenshots and for machines without a display (e.g. CI), one frame can be
rendered straight to pixels — no window needed:

```rust
let pixels: Vec<u8> = sky::render_offscreen(&craft_a, &craft_b, &camera, 1280, 720)?; // RGBA8
```

`cargo run --example headless` writes such a frame to `sky_frame.png`
(optionally with a camera override: `-- x y z pitch azimuth roll`).

## Development

```sh
cd sky
cargo test                     # unit tests + a GPU integration test (skips without a GPU)
cargo run --example headless   # render one frame to sky_frame.png without a window
cargo run --example demo       # open the window (requires a desktop session)
```
