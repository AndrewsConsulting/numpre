fn main() {
    println!("cargo:rerun-if-changed=tests/vforce_shim.c");
    #[cfg(feature = "vforce-shim")]
    cc::Build::new().file("tests/vforce_shim.c").compile("vforce_shim");
}
