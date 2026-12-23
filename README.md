# QuadShellFiniteElement.jl

`QuadShellFiniteElement.jl` is a Julia package that implements a **4-node quadrilateral shell finite element** with drilling degrees of freedom (DOF). The element combines membrane, Mindlin plate bending, and transverse shear stiffness contributions into a 24-DOF shell element suitable for linear static and elastic buckling analysis of shell structures. It is the quadrilateral companion of [TriShellFiniteElement.jl](https://github.com/runtosolve/TriShellFiniteElement.jl) and follows the same code structure and conventions.

The element formulation is the "4+2" Mindlin quadrilateral of S. Ádány: the five shell displacement functions (u, v, w, θₓ, θᵧ) are interpolated with the four bilinear corner shape functions plus two quadratic bubble functions N₅ = 1 − ξ², N₆ = 1 − η² whose amplitudes are removed by static condensation. It is documented in

> Moen, C.D. and Ádány, S. (2025). "Thin shell finite element formulations implemented in open-source software." *Proceedings of the Annual Stability Conference, Structural Stability Research Council*, Louisville, Kentucky.

and coded in MATLAB as `ke_uv_4n_condens_from_12to8dof_num.m` and `ke_wt_4n_condens_from_18to12dof_num.m` (element type `q42`). The Julia element reproduces those MATLAB matrices to machine precision (see `test/`).

---

## Key Features

- 4-node quadrilateral shell element with 6 DOF per node (u, v, w, θₓ, θᵧ, θᵤ)
- Composite element formulation combining:
  - In-plane membrane stiffness (4 + 2 shape functions, 12 → 8 DOF by static condensation, 2×2 Gauss)
  - Out-of-plane Mindlin–Reissner plate bending and transverse shear stiffness with 5/6 shear correction factor (4 + 2 shape functions, 18 → 12 DOF by static condensation, 3×3 Gauss)
  - Drilling DOF: Hughes–Brezzi term γ∫(θᵤ − ½(∂v/∂x − ∂u/∂y))² dA (default), or the MATLAB q42 penalty stiffness of 1/100 of the smallest rotational diagonal term (`drilling = :penalty`)
  - Optional Tessler–Hughes type shear relaxation factor `Cs` to remove residual shear locking in thin plates
- Geometric stiffness matrix for linear buckling analysis (Moen & Ádány 2025, Eq. 11–13)
- Membrane stress recovery in the element local frame and a consistent uniform pressure load vector
- Integration with [Ferrite.jl](https://ferrite-fem.github.io/Ferrite.jl/) for mesh handling, DOF management, quadrature and shape function gradients
- Local-to-global coordinate transformation for arbitrarily oriented and mildly warped quadrilaterals in 3D space (average-plane projection of `ct_4node_g2e.m`)

---

## Element Formulation

The element has **24 DOF total** (4 nodes × 6 DOF/node):

```
Node DOF: [u, v, w, θₓ, θᵧ, θᵤ]
```

- **u, v** — in-plane translations (membrane)
- **w** — out-of-plane translation (bending/shear)
- **θₓ, θᵧ** — bending rotations, with γₓᵤ = ∂w/∂x + θᵧ and γᵧᵤ = ∂w/∂y − θₓ
- **θᵤ** — drilling rotation (in-plane rotation)

The local element stiffness is assembled from:

| Contribution | Uncondensed | Condensed | Notes |
|---|---|---|---|
| Membrane | 12×12 | 8×8 | Plane stress, 6 shape functions × 2 DOF, 2×2 Gauss |
| Bending + shear | 18×18 | 12×12 | Mindlin plate, 6 shape functions × 3 DOF (w, θₓ, θᵧ), 3×3 Gauss, condensed together |
| Drilling | — | 24×24 rank-4 term (Hughes–Brezzi) or 4 diagonal terms (penalty) | see *Drilling degree of freedom* below |

Element matrices are formed in a local planar frame whose normal is perpendicular to the average plane of the four (possibly warped) nodes, then rotated to global XYZ. In the assembled global matrices the DOFs follow the Ferrite field order (`:u` translations of the four nodes, then `:θ` rotations).

---

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/runtosolve/QuadShellFiniteElement.jl")
```

---

## Basic Usage

### Element-Level Stiffness Matrices

```julia
using Ferrite, Tensors, QuadShellFiniteElement

E = 200_000.0   # Young's modulus (MPa)
ν = 0.30        # Poisson's ratio
t = 1.0         # Shell thickness (mm)

# Element node coordinates in the local 2D system, counter-clockwise
x = [Tensors.Vec((0.0, 0.0)),
     Tensors.Vec((100.0, 0.0)),
     Tensors.Vec((100.0, 100.0)),
     Tensors.Vec((0.0, 100.0))]

ip4 = IP4()      # 4 bilinear shape functions (geometry, geometric stiffness)
ip6 = IP6()      # 4 bilinear + 2 bubble shape functions (elastic stiffness)
qr_m = QuadratureRule{RefQuadrilateral}(2)   # 2×2 Gauss, membrane
qr_b = QuadratureRule{RefQuadrilateral}(3)   # 3×3 Gauss, bending + shear

# 24×24 local element stiffness, node dofs [u v w θx θy θz]
Ke = QuadShellFiniteElement.local_elastic_stiffness_matrix!(qr_m, qr_b, ip4, ip6, E, ν, t, x)

# Uncondensed building blocks
cv = CellValues(qr_b, ip6, ip4)
reinit!(cv, x)
Dm = QuadShellFiniteElement.calculate_membrane_constitutive_matrix(E, ν, t)
Db = QuadShellFiniteElement.calculate_bending_constitutive_matrix(E, ν, t)
Ds = QuadShellFiniteElement.calculate_shear_constitutive_matrix(E, ν, t)
Ke_m = QuadShellFiniteElement.calculate_element_membrane_stiffness_matrix(Dm, cv)  # 12×12
Ke_b = QuadShellFiniteElement.calculate_element_bending_stiffness_matrix(Db, cv)   # 18×18
Ke_s = QuadShellFiniteElement.calculate_element_shear_stiffness_matrix(Ds, cv)     # 18×18
Ke_wt = QuadShellFiniteElement.static_condensation(Ke_b + Ke_s, 12)                # 12×12
```

### Global Stiffness Assembly

```julia
using Ferrite, QuadShellFiniteElement

E = 200_000.0
ν = 0.30
t = 1.0

# Build a quadrilateral mesh with 3D nodes and the DOF handler
grid = let grid_2D = generate_grid(Quadrilateral, (10, 10), Vec((0.0, 0.0)), Vec((1000.0, 1000.0)))
    Grid(grid_2D.cells, [Node((n.x[1], n.x[2], 0.0)) for n in grid_2D.nodes])
end
ip = Lagrange{RefQuadrilateral, 1}()
dh = DofHandler(grid)
add!(dh, :u, ip^3)   # u, v, w translations
add!(dh, :θ, ip^3)   # θₓ, θᵧ, θᵤ rotations
close!(dh)

ip4 = IP4(); ip6 = IP6()
qr_m = QuadratureRule{RefQuadrilateral}(2)
qr_b = QuadratureRule{RefQuadrilateral}(3)

# Assemble the global elastic stiffness
K = allocate_matrix(dh)
K = QuadShellFiniteElement.assemble_global_Ke!(K, dh, qr_m, qr_b, ip4, ip6, E, ν, t)

# Consistent nodal loads of a uniform pressure p along the element normals
f = zeros(ndofs(dh))
QuadShellFiniteElement.assemble_pressure_load!(f, dh, qr_m, ip4, 0.001)
```

### Buckling Analysis

After solving the linear static problem `K u = f` under the reference load:

```julia
# membrane stresses in each element's local frame at the 2×2 Gauss points
qr_g = QuadratureRule{RefQuadrilateral}(2)
σXX, σYY, τXY = QuadShellFiniteElement.element_membrane_stresses(dh, u, ip4, E, ν, t; qr = qr_g)

# geometric stiffness from the stress resultants σ·t
Kg = allocate_matrix(dh)
Kg = QuadShellFiniteElement.assemble_global_Kg!(Kg, dh, qr_g, ip4, σXX .* t, σYY .* t, τXY .* t)

# Solve the generalized eigenvalue problem K·φ = λ·(-Kg)·φ on the free dofs
# using your preferred eigensolver; λ scales the reference load to the buckling load.
```

---

## Drilling degree of freedom

The drilling rotation θᵤ (about the element normal) has no stiffness of its own in a Mindlin shell. Two treatments are available through the `drilling` keyword of `local_elastic_stiffness_matrix!` and `assemble_global_Ke!`:

- `drilling = :hughes_brezzi` (default, `DEFAULT_DRILLING`): the Hughes & Brezzi (1989) term γ∫(θᵤ − ½(∂v/∂x − ∂u/∂y))² dA with γ = `drilling_gamma` × G t (`DEFAULT_DRILLING_GAMMA = 1.0`), integrated with the membrane quadrature on the bilinear corner functions. It ties θᵤ to the in-plane rotation of the membrane displacement field, so a rigid in-plane rotation costs no energy and the full 24×24 matrix has exactly six zero-energy modes.
- `drilling = :penalty`: S. Ádány's MATLAB q42 treatment, a diagonal penalty of 1/100 of the smallest rotational diagonal term on each θᵤ. This is the form reproduced to machine precision by the MATLAB/Octave reference tests.

The choice does not matter for flat plates (all benchmarks below are identical to 4–6 digits), but it decides the torsional behavior of folded and curved meshes. In Saint-Venant torsion every plate strip rotates in-plane at the rate β′h, which the absolute penalty resists, so the torsion constant of a rounded lipped C comes out 2.1 × too large on a 4-per-flat / 5-per-corner mesh and 3.4 × on a finer one, with a spurious net in-plane end reaction. Removing the penalty swings the other way: a strip's twisting moment cannot cross a fold line into its neighbor, every fold behaves like a Mindlin free edge and J drops by ≈ 0.63 t⁴/3 per fold (12 % low for the lipped C). The Hughes–Brezzi term transfers the moment across folds and gives J within 1 % of the exact 2D Saint-Venant value, independent of mesh and insensitive to γ between 0.1 and 10 G t. `test/runtests.jl` ("torsion of folded strips") twists a flat strip, the same strip folded at 5°, 30° and 90°, and a rounded lipped C with a warping-free static twist (Moen 2008, Sec. 4.2.7.3.2.3) and checks these statements.

```julia
K = QuadShellFiniteElement.assemble_global_Ke!(K, dh, qr_m, qr_b, ip4, ip6, E, ν, t; drilling = :penalty)   # MATLAB q42
```

---

## Shear Relaxation Factor `Cs`

With `Cs = 0` the element is exactly the MATLAB `q42` element. Its two condensed bubble modes remove the shear locking of the bilinear Mindlin quadrilateral in beam-like bending, but not in general plate bending: for thin plates meshed with elements much larger than the thickness the parasitic shear stiffness still dominates and buckling loads come out too high. To control this the transverse shear stiffness is scaled by `1 / (1 + Cs * alpha)`, where `alpha` is the ratio of the element shear to bending rotational stiffness (a Tessler–Hughes type relaxation), as in `TriShellFiniteElement.jl`.

`Cs` is a keyword argument of `assemble_global_Ke!` and `local_elastic_stiffness_matrix!` with default `QuadShellFiniteElement.DEFAULT_SHEAR_RELAXATION = 0.1`, calibrated on plate buckling benchmarks (`test/runtests.jl`). Simply supported square plate in uniform compression, exact k = 4.0, thickness/width = 1/105:

| Elements across width | `Cs = 0.0` | `Cs = 0.05` | `Cs = 0.1` | `Cs = 0.2` |
|---|---|---|---|---|
| 8  | 5.38 | 4.10 | 3.94 | 3.79 |
| 10 | 4.56 | 4.04 | 3.94 | 3.83 |
| 16 | 4.07 | 3.98 | 3.94 | 3.89 |
| 24 | 3.99 | 3.97 | 3.95 | 3.92 |

With `Cs = 0` the result at a fixed mesh also depends strongly on thickness (10×10 mesh: k = 14.4, 5.70, 4.56, 4.06 for b/t = 460, 184, 105, 46); with `Cs = 0.1` it is thickness independent (k = 3.95, 3.95, 3.94, 3.88). The clamped square plate gives k = 9.96 at 16×16 (exact ≈ 10.07). Pass `Cs = 0.0` to recover the unrelaxed element:

```julia
K = QuadShellFiniteElement.assemble_global_Ke!(K, dh, qr_m, qr_b, ip4, ip6, E, ν, t; Cs = 0.0)
```

---

## Validation against Moen & Ádány (2025)

The SSRC 2025 paper studies a 100 mm × 1000 mm plate (E = 200000 MPa, ν = 0.30), simply supported at the short ends, for a thick (t = 100 mm) and a thin (t = 2 mm) case. `test/runtests.jl` reproduces the examples of Section 5 with this element (`Cs = 0.1`):

| Example | Mesh | Analytical | QuadShellFiniteElement.jl |
|---|---|---|---|
| Out-of-plane bending, midspan line load 1 N/mm, t = 2 | 20 × 2 | 156.25 mm | 156.46 mm |
| Out-of-plane bending, midspan line load 1 N/mm, t = 2 | 92 × 10 | 156.25 mm | 156.12 mm |
| Out-of-plane bending, uniform pressure 0.001 N/mm², t = 2 | 20 × 2 | 97.657 mm | 97.57 mm |
| Out-of-plane bending, midspan line load 1000 N/mm, t = 100 | 92 × 10 | 1.289 mm | 1.290 mm |
| In-plane bending, midspan line load 1000 N/mm, t = 2 | 92 × 10 | 64.45 mm | 64.99 mm |
| Column buckling stress, t = 2 | 92 × 10 | 0.65797 N/mm² | 0.6586 N/mm² |
| Column buckling stress, t = 100 | 30 × 4 | 1603.78 N/mm² | 1602 N/mm² |

The thick cases include the Mindlin shear deformation (Euler–Bernoulli would give 1.25 mm).

---

## Tests

```julia
using Pkg; Pkg.test("QuadShellFiniteElement")
```

`test/runtests.jl` checks the element matrices on a distorted, warped and tilted quadrilateral against two independent references: `test/reference/octave_q42/`, the matrices written by S. Ádány's unmodified MATLAB routines (`ct_4node_g2e.m`, `ke_uv_4n_condens_from_12to8dof_num.m`, `ke_wt_4n_condens_from_18to12dof_num.m`, `add_drill.m`, `rotate3d.m`) run in GNU Octave with `test/reference/make_reference.m`, and `test/adany_matlab_reference.jl`, a line-by-line Julia transcription of the same routines. Agreement is to round-off (relative difference of order 1e-15). The MATLAB comparisons use `drilling = :penalty`. The suite also verifies symmetry, six rigid body modes (with and without the drilling dofs for the Hughes–Brezzi form), a constant-strain membrane patch test and the torsion of folded strips described above; runs the SSRC 2025 benchmarks above; and solves simply supported and clamped rectangular plate buckling problems, including thickness independence and invariance to the plate's orientation in 3D. `test/benchmarks.jl` holds the mesh and solver drivers shared by the tests. `test/plasticity_tests.jl` covers the return mapping, the consistent tangents and the elastic-plastic strips; `test/corotational_tests.jl` checks the rotation maps, the polar alignment of the frame and its spin gradient against finite differences, that a finite rigid motion of a warped element gives no force and that a deformed element's force and tangent rotate with it, the consistency of the corotational tangent, the cantilever strip rolled into an arc and the elastica under a tip load, and that a cantilever solved in a rotated position gives the rotated answer.

---

## Elastic–plastic, geometrically nonlinear analysis

Version 0.3.0 adds von Mises plasticity with isotropic hardening and a geometrically nonlinear
internal force vector / tangent stiffness, with the same API in TriShellFiniteElement.jl and
QuadShellFiniteElement.jl (`src/plasticity.jl` and `src/solver.jl` are shared verbatim).

- **Material**: `J2PlaneStress(E, ν, hardening)` with `IsotropicHardening(εp, σ)`, a piecewise-linear
  true stress – equivalent plastic strain table (first point = initial yield, constant beyond the last
  point, like ABAQUS `*PLASTIC`); `IsotropicHardening(σy)` is perfectly plastic and
  `IsotropicHardening(σy, H)` linear hardening. The plane-stress return mapping is the projected
  algorithm of Simo & Taylor (1986) with a safeguarded scalar Newton on the plastic multiplier and
  the algorithmically consistent tangent (checked against finite differences in the tests).
- **Section**: `ShellSection(mat, t; nlayers = 5, rule = :gauss | :simpson)` integrates the layer
  stresses through the thickness into membrane forces and moments and the coupled section tangent;
  `rule = :simpson` with an odd `nlayers` includes the surfaces and the midplane (ABAQUS shell default).
- **Element**: total Lagrangian in each element's initial local frame. The membrane strain is the
  Green–Lagrange strain of the midsurface with the gradients of all three displacements
  (`εx = u,x + ½(u,x² + v,x² + w,x²)`, …), the same quadratic terms the geometric stiffness of the
  linear buckling analysis is built from; the curvatures are linear in the rotations and the
  transverse shear and drilling terms stay linear elastic (with the same `Cs` relaxation and drilling
  treatment as the linear element). The tangent at zero displacement is exactly the matrix of
  `assemble_global_Ke!`. The 4 + 2 interpolation is kept for all five displacement functions; the ten
  bubble amplitudes are element-internal variables condensed out of the element tangent and
  residual at every evaluation and updated from the stored linearization before the next one
  (as in enhanced-assumed-strain elements), so the DofHandler is unchanged. On its own this
  formulation is meant for moderate rotations (about 1 % error in the response at 7°, 10 % at 26°);
  see the corotational frame below for large rotations.
- **Corotational frame** (`corotational = true`, the default since 0.4.0): the element above is
  evaluated on deformational displacements measured in a frame that follows the element
  (`src/corotational.jl`, the element-independent corotational formulation of Nour-Omid & Rankin
  1991 and Felippa & Haugen 2005). The frame normal is the one of `calculation_rotation_matrix`
  built on the current node positions, and the in-plane axes are aligned with the polar
  decomposition of the element's in-plane deformation gradient at the centroid (the "best fit"
  frame: the deformational displacements carry no mean rotation, so a pure stretch does not rotate
  the frame relative to the material). The deformational translations are the current local
  positions minus the initial ones, and the deformational rotation of a node is `log(Tᵀ Rₐ T0)`. The nodal
  rotation dofs are rotation vectors (`Rₐ = exp(skew(θₐ))`), updated additively by the solver, so
  rotations of any size are handled as long as no nodal rotation vector reaches 2π. The internal
  force is projected (`Pᵀ f̄`, which makes it exactly self-equilibrated) and the tangent is the
  consistent one of the projected force: material part `Pᵀ K̄ P`, projector and rotational
  geometric terms, and the rotation-vector maps `H(θ)` with their derivatives. The one usual
  approximation, dropping the term that multiplies the resultant moment of the core force about
  the centroid, is second order in the deformation of a flat element (first order for a warped
  element), so Newton keeps its quadratic convergence. A cantilever strip with 20 elements rolled
  into a semicircle by an end moment is within 2 % of the exact arc (0.13 % with 40 elements), and
  the tip deflection, shortening and rotation of the elastica under a tip load `PL²/EI = 1, 2, 5`
  are within 0.03–0.3 % of Mattiasson's values (10 %, 33 % and 54 % errors without the frame).
  `corotational = false` gives the total Lagrangian element of 0.3.x.
- **Model and solver**: `PlasticShellModel(dh, section; Cs, drilling, drilling_gamma, corotational)` stores the
  element data and plastic history, `assemble_internal!(K, f, model, u)` assembles the tangent and
  internal force, `commit!` / `restore!` accept or discard the state of a step, `element_results`
  returns membrane forces, moments, equivalent plastic strain and layer stresses, and
  `displaced_grid` imposes an imperfection. `solve_nonlinear(model, ch; ...)` is an incremental
  Newton–Raphson driver for a Ferrite `ConstraintHandler` whose Dirichlet values depend on the
  pseudo-time (displacement control) and/or an external load `f_ext(t)`, with a tangent predictor
  at each step, a backtracking line search, adaptive step cutting/growing and optional artificial
  damping (`damping = :auto`, the `*STATIC, STABILIZE` idea with a unit-density lumped mass
  from `lumped_mass`) for mode jumps and snaps under displacement control.

```julia
using QuadShellFiniteElement, Ferrite
M = QuadShellFiniteElement

hard = IsotropicHardening([0.0, 0.0016, 0.0259, 0.07, 0.1407, 0.1988],      # true plastic strain
                          [33.0, 34.31, 42.14, 51.35, 60.86, 65.5])          # true stress, ksi
mat = J2PlaneStress(29500.0, 0.3, hard)
sec = ShellSection(mat, 0.0346; nlayers = 5, rule = :simpson)
model = PlasticShellModel(dh, sec)              # dh: fields :u, :θ on the (imperfect) mesh

ch = ConstraintHandler(dh)                      # displacement control: edges move ±t·δmax
add!(ch, Dirichlet(:u, perimeter, (x, t) -> [0.0], [3]))
add!(ch, Dirichlet(:u, edge_x0, (x, t) -> [t * δmax], [1]))
add!(ch, Dirichlet(:u, edge_xL, (x, t) -> [-t * δmax], [1]))
close!(ch)

hist = solve_nonlinear(model, ch; reaction_dofs = u_dofs_of_edge_xL, Δt = 0.01, Δt_max = 0.02)
P = -hist.P                                     # reaction (compression positive) vs hist.t
res = element_results(model, hist.u)            # N, M, ε̄p, layer stresses per integration point
```

### Validation: stiffened element loaded to collapse (Moen 2008, Section 7.1)

The simply supported plate of Moen (2008), "Direct Strength Design of Cold-Formed Steel Members
with Perforations", PhD dissertation, Johns Hopkins University, Section 7.1 (h = 3.4 in, L = 27.2 in,
t = 0.0346 in, E = 29500 ksi, ν = 0.3, the true stress–strain curve of Fig. 7.1, loaded edges
displaced uniformly, imperfection = fundamental buckling mode scaled to d₁/t) was run with this
element on a 128 × 16 mesh (2048 elements) with 5 Simpson layers and compared with the ABAQUS S9R5
results of the dissertation. See the study in
`RunToSolve/Projects/OneRack/base_plate_modeling_2025/Tri_Quad_isotropic_hardening_plasticity_CDM_dissertation_plates_2026`
for the scripts, all cases (imperfection series, Fig. 7.2 boundary conditions, slotted hole) and figures.

| quantity | Moen (2008) | QuadShellFiniteElement |
|---|---|---|
| elastic buckling Pcr/Pᵧ | 0.33 (Fig. 7.16) | 0.332 |
| peak load, d₁/t = 0.34, P/Pᵧ | 0.50 (Fig. 7.17) | 0.504 |
| δ/t at the peak | ≈ 0.50 | 0.52 |
| effective width at the peak, midplane S11, hₑ/h | 0.51 (0.48–0.55, Fig. 7.21) | 0.54 (0.52–0.58) |

---

## Dependencies

| Package | Role |
|---|---|
| [Ferrite.jl](https://github.com/Ferrite-FEM/Ferrite.jl) | Mesh, DOF handler, cell values, quadrature |
| [Tensors.jl](https://github.com/Ferrite-FEM/Tensors.jl) | Coordinate vectors and tensor operations |
| LinearAlgebra | Matrix operations (standard library) |
| SparseArrays | Artificial damping diagonal in the nonlinear solver (standard library) |
| [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl) | Small fixed-size vectors and matrices in the plasticity and corotational routines |
| [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl) | Spin gradient of the corotational frame and derivatives of the rotation-vector maps (already a dependency of Tensors) |

---
