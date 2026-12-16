"""Counter smoke requires NCU only. Version pairing applies to combined profiling."""
def should_smoke(ncu_path):
 return bool(ncu_path)
def combined_versions_ok(ncu_version,nsys_version):
 return bool(ncu_version and nsys_version and ncu_version>=nsys_version)
