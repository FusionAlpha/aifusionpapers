#!/usr/bin/env bash
# Fixed tokamak profile and rotation experiments. All objects and executables are temporary.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?Supply the GACODE source directory}" && pwd)
mode=${2:-all}
case "$mode" in
    all|profiles|rotation) ;;
    *) echo "Select all, profiles or rotation" >&2; exit 2 ;;
esac
out=$(pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/tokamak.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
math=(-llapack -lblas)
if [ "$(uname -s)" = Darwin ]; then math=(-framework Accelerate); fi
fc=(mpifort -O2 -fopenmp -fdefault-real-8 -fdefault-double-8 -std=legacy
    -ffixed-line-length-none -ffree-line-length-none -I"$root/shared/nclass")
s="$root/neo/src"
"${fc[@]}" -c "$root"/shared/UMFPACK/{mc13e,mc21b,umd*}.f "$root"/shared/nclass/*.f \
    "$root"/shared/math/gauss_legendre.f90 "$root"/f2py/geo/geo.f90 \
    "$root"/f2py/expro/{expro,expro_util,expro_comm,expro_locsim}.f90 \
    "$s"/neo_{globals,energy_grid,interface,allocate_profile}.f90 \
    "$s"/neo_{umfpack,sparse_solve}.F90 \
    "$s"/neo_{equilibrium,g_velocitygrids,rotation,nclass_dr,theory,transport,3d_driver}.f90 \
    "$s"/neo_{check,compute_fcoll,neural,do,error,init_serial,make_profiles,run,spitzer}.f90 \
    "$here"/cases.f90
if [ "$mode" != rotation ]; then
    "${fc[@]}" *.o "$here/reference.f90" "${math[@]}" -o reference
    "${fc[@]}" *.o "$here/scan.f90" "${math[@]}" -o scan
    ./reference < "$here/surfaces.csv" > "$out/reference.csv"
    ./scan < "$here/surfaces.csv" > "$out/scan.csv"
fi
if [ "$mode" != profiles ]; then
    # Only this executable uses the reg19 projection. Compile into the temporary
    # directory after linking both nonrotating programs with the original driver.
    "${fc[@]}" -c "$here/rotation.f90"
    "${fc[@]}" -cpp -Dneo_sparse_solve=reg19_projection -c "$s/neo_do.f90"
    "${fc[@]}" *.o "${math[@]}" -o rotation
    cp "$root/neo/tools/input/reg19/input.gacode" ./input.gacode
    ./rotation > "$out/rotation.csv"
fi
cd "$out"
"${PYTHON:-python3}" "$here/figures.py" "$mode"
