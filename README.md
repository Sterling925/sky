# Sky


## About

This project is a rust crate/library that renders a window showing two objects flying in the sky above a surface.
The surface just looks like a grassy field or planes, similar to a video game style.
The objects flying just look like basic model planes or rockets in a similar video game style.
The simplest option is the objects are just 3D elongated triangles.


The image window is rendered by Rust crate [WGPU](https://docs.rs/wgpu/latest/wgpu/).

This project targets local desktops running in Linux with Nvidia GPU's.

## How to use

The library provides a basic API that exposes methods like:


```rust

struct Location{
    x: f64, // x coordinate meters
    y: f64, // y coordinate meters
    z: f64, // Altitude meters
    p: f64, // pitch degrees from level
    a: f64, // Azimuth degrees from true north AKA 0 deg
}

struct CraftMetrics{
    mass: f64,
    max_thrust: f64,
    drag_coefficient: f64,
    cruz_speed: f64, // Common level flight speed meters/second
    rate_of_turn:f64, // degrees per second the craft can turn
    // ...
}

struct Craft{
    location: Location, // The initial location of the craft
    metrics: CraftMetrics,
    name: String,  // A unique name to assign the object for logging and display
    style: String, // The TBD style to render teh object like "rocket", "plane", "quad_copter", etc
    color: String, // The color to render the object "blue", "red", etc
    flags: String, // Visual specializers TBD
}
```

```rust
pub fn new(craft_a: Craft, craft_b: Craft) -> Self;
```

```rust
pub fn update(craft_a_location: Location, craft_a_flags: String, craft_b_location: Location, craft_b_flags: String) -> Result<(), String>;
```

```rust
pub fn render(camera_location: Location) -> Result<(), String>;
```


A rust project would pull in this library and call the above API methods periodically calling `update()` and `render()` to update the displayed image. The caller would be driving the game and updating locations while this library just renders it to a window for the user to view.

