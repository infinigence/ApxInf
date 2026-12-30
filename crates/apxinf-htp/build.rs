fn main() {
    if std::env::var_os("CARGO_FEATURE_NATIVE").is_none()
        || std::env::var("TARGET").as_deref() != Ok("aarch64-linux-android")
    {
        return;
    }
    for (env, kind, name) in [
        ("APX_RPC_LIB_DIR", "static", "apxgraph_rpc"),
        ("APX_VENDOR_LIB_DIR", "dylib", "cdsprpc"),
    ] {
        println!("cargo:rerun-if-env-changed={env}");
        let dir = std::env::var(env).expect("use crates/apxinf-htp/build-android.sh");
        let lib = if kind == "static" {
            "libapxgraph_rpc.a"
        } else {
            "libcdsprpc.so"
        };
        println!("cargo:rerun-if-changed={dir}/{lib}");
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib={kind}={name}");
    }
}
