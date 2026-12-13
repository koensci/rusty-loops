#![forbid(unsafe_code)]
//! `rusty-loops-core`: Pure-Rust biophysical deconvolution engine for chromatin
//! loops, directional extrusion stripes, barrier impedances, and microcompartments.

pub mod caller;
pub mod dd;
pub mod deconvolve;
pub mod hub_network;
pub mod io;
pub mod matrix;
pub mod model1d;
pub mod prony;
pub mod ps_scaling;
pub mod psf;
pub mod refine;
