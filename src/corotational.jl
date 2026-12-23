# --------------------------------------------------------------------------------------------
# Element-independent corotational (EICR) kinematics for the nonlinear shell elements.
#
# This file is shared verbatim between QuadShellFiniteElement.jl and TriShellFiniteElement.jl.
#
# Nour-Omid & Rankin (1991), "Finite rotation analysis and consistent linearization using
# projectors", CMAME 93; Felippa & Haugen (2005), "A unified formulation of small-strain
# corotational finite elements: I. Theory", CMAME 194.
#
# The element of nonlinear.jl (the "core" element) is formulated in the initial local frame T0 of
# the element and is accurate for moderate rotations only. Here the core element is evaluated on
# deformational displacements measured in a frame T that follows the element: T is the frame of
# `calculation_rotation_matrix` built on the current nodal positions xₐ = Xₐ + uₐ, and
#
#   ūₐ = Tᵀ (xₐ − c) − T0ᵀ (Xₐ − c0)           (c, c0 the current and initial centroids)
#   R̄ₐ = Tᵀ Rₐ T0,   θ̄ₐ = log(R̄ₐ)             (Rₐ = exp(skew(θₐ)) the nodal rotation)
#
# are the deformational translations and rotation vectors fed to the core element. The global
# nodal rotation dofs θₐ are rotation vectors (the rotation of the nodal frame is exp(skew(θₐ)));
# the solver updates them additively, which is exact as long as |θₐ| < 2π. The rigid rotation of
# the element is removed exactly for any size of rotation, and the core element's own geometric
# nonlinearity covers the moderate rotations that remain inside an element.
#
# Internal force and consistent tangent (local frame, spin variables, nodal block order
# [u v w θx θy θz]): with the core force f̄ and tangent K̄ at d̄ = (ūₐ, θ̄ₐ),
#
#   f̄_H  = Hinvᵀ f̄,   K̄_H = Hinvᵀ K̄ Hinv + Λ Hinv       (Hinv = blockdiag(I, H(θ̄ₐ)⁻¹))
#   f_P  = Pᵀ f̄_H,   P = I − S G                        (projector; S the rigid-motion levers,
#                                                        G the centroid and frame-spin gradients)
#   K_P  = Pᵀ K̄_H P + Gᵀ 𝔽 P − F_nm G_ω                 (projector and rotational geometric terms)
#
# then rotated to the global frame, and finally the spin variables are traded for the rotation
# vectors θₐ: f = Hgᵀ f_w, K = Hgᵀ K_w Hg + blockdiag(0, L(θₐ, mₐ)), Hg = blockdiag(I, H(θₐ)).
# H(θ) is the map from a rotation-vector increment to the spatial spin, δω = H(θ) δθ, and
# L(θ, m) = ∂(H(θ)ᵀ m)/∂θ. The only approximation in the tangent is the usual one: the term
# multiplying the resultant moment of f̄_H about the centroid is dropped, because that resultant
# vanishes to second order in the deformational displacements (to first order for a warped
# quadrilateral, whose core element works on the projected planar geometry).
#
# The element frame: the normal j3 = a × b/|a × b| and a provisional j1 = a/|a| come from two
# vectors a = Σₖ sa[k] xₖ and b = Σₖ sb[k] xₖ of the node positions (the frame of
# `calculation_rotation_matrix`; `sa`, `sb` are the element package's `FRAME_A`, `FRAME_B` in
# nonlinear.jl). The in-plane axes are then rotated by the angle ψ of the polar decomposition
# F = R(ψ) U of the element's in-plane deformation gradient F = Σₐ x̄ₐ ⊗ ∇Nₐ (∇Nₐ the shape
# function gradients at the centroid of the initial element), so that the deformational
# displacements carry no mean rotation: the "best fit" frame of Felippa & Haugen. A pure stretch
# of a triangle then does not rotate its frame, which the frame of edge 1-2 would do by O(ε).
# --------------------------------------------------------------------------------------------

const Vec3 = SVector{3,Float64}
const Mat3 = SMatrix{3,3,Float64,9}

@inline skew(v) = @SMatrix [0 -v[3] v[2]; v[3] 0 -v[1]; -v[2] v[1] 0]

"rotation matrix exp(skew(θ)) of the rotation vector θ (Rodrigues)"
function rotation_matrix(θ::SVector{3,T}) where {T}
    φ2 = dot(θ, θ)
    S = skew(θ)
    if φ2 < 1e-6              # series: the closed forms cancel for small angles
        a = 1 - φ2 / 6 * (1 - φ2 / 20)
        b = (1 - φ2 / 12 * (1 - φ2 / 30)) / 2
    else
        φ = sqrt(φ2)
        a = sin(φ) / φ
        b = (1 - cos(φ)) / φ2
    end
    return one(SMatrix{3,3,T,9}) + a * S + b * (S * S)
end

"rotation vector θ with exp(skew(θ)) = R, |θ| ≤ π"
function rotation_vector(R::SMatrix{3,3})
    c = clamp((tr(R) - 1) / 2, -1.0, 1.0)
    w = SVector(R[3, 2] - R[2, 3], R[1, 3] - R[3, 1], R[2, 1] - R[1, 2])     # 2 sin φ n
    s = norm(w) / 2
    φ = atan(s, c)
    if φ < 1e-3
        return w * ((1 + φ^2 / 6 * (1 + 7φ^2 / 60)) / 2)
    elseif φ > π - 1e-3
        # the axis from the symmetric part n nᵀ = (R + Rᵀ − 2 cos φ I) / (2 (1 − cos φ))
        A = (R + R') / 2 - c * one(Mat3)
        k = argmax(SVector(A[1, 1], A[2, 2], A[3, 3]))
        n = A[:, k] / sqrt(A[k, k] * (1 - c))
        s = dot(n, w) < 0 ? -1.0 : 1.0
        return (s * φ) * n
    else
        return w * (φ / (2 * sin(φ)))
    end
end

"H(θ) with δω = H(θ) δθ: the spatial spin of exp(skew(θ)) for an increment δθ of the rotation vector"
function spin_map(θ::SVector{3,T}) where {T}
    φ2 = dot(θ, θ)
    S = skew(θ)
    if φ2 < 1e-6
        b = (1 - φ2 / 12 * (1 - φ2 / 30)) / 2
        c = (1 - φ2 / 20 * (1 - φ2 / 42)) / 6
    else
        φ = sqrt(φ2)
        b = (1 - cos(φ)) / φ2
        c = (φ - sin(φ)) / (φ2 * φ)
    end
    return one(SMatrix{3,3,T,9}) + b * S + c * (S * S)
end

"inverse of [`spin_map`](@ref)"
function spin_map_inv(θ::SVector{3,T}) where {T}
    φ2 = dot(θ, θ)
    S = skew(θ)
    if φ2 < 1e-4
        η = (1 + φ2 / 60 * (1 + φ2 / 42)) / 12
    else
        φ = sqrt(φ2)
        η = (1 - (φ / 2) * cos(φ / 2) / sin(φ / 2)) / φ2
    end
    return one(SMatrix{3,3,T,9}) - S / 2 + η * (S * S)
end

"∂(H(θ)ᵀ m)/∂θ at fixed m"
dspin_map_T(θ::Vec3, m::Vec3) = ForwardDiff.jacobian(t -> spin_map(t)' * m, θ)::Mat3

"∂(H(θ)⁻ᵀ m)/∂θ at fixed m"
dspin_map_invT(θ::Vec3, m::Vec3) = ForwardDiff.jacobian(t -> spin_map_inv(t)' * m, θ)::Mat3

"""
    reference_gradients(x) -> ∇N

In-plane gradients of the shape functions at the centroid of an element with the planar node
positions `x` (2D, counter-clockwise): the constant gradients of the linear triangle, or the
gradients of the bilinear quadrilateral at ξ = η = 0.
"""
function reference_gradients(x::AbstractVector{SVector{2,Float64}})
    n = length(x)
    if n == 3
        twoA = (x[2][1] - x[1][1]) * (x[3][2] - x[1][2]) - (x[3][1] - x[1][1]) * (x[2][2] - x[1][2])
        return [SVector(x[2][2] - x[3][2], x[3][1] - x[2][1]) / twoA,
                SVector(x[3][2] - x[1][2], x[1][1] - x[3][1]) / twoA,
                SVector(x[1][2] - x[2][2], x[2][1] - x[1][1]) / twoA]
    elseif n == 4
        dξ = (SVector(-0.25, -0.25), SVector(0.25, -0.25), SVector(0.25, 0.25), SVector(-0.25, 0.25))
        J = sum(x[a] * dξ[a]' for a in 1:4)          # ∂x/∂ξ
        return [SMatrix{2,2}(inv(J))' * dξ[a] for a in 1:4]
    else
        throw(ArgumentError("3 or 4 nodes"))
    end
end

"""
    element_frame(x, sa, sb) -> (T, a, b, |a|, |a × b|)

Provisional frame of the node positions `x` from the vectors `a = Σ sa[k] x[k]` and
`b = Σ sb[k] x[k]`: `j1 = a/|a|`, `j3 = a × b/|a × b|`, `j2 = j3 × j1`, the frame of
`calculation_rotation_matrix`.
"""
function element_frame(x, sa, sb)
    E = eltype(x[1])
    a = zero(SVector{3,E}); b = zero(SVector{3,E})
    @inbounds for k in eachindex(x)
        a += sa[k] * x[k]; b += sb[k] * x[k]
    end
    n = cross(a, b)
    j1 = a / norm(a)
    j3 = n / norm(n)
    j2 = cross(j3, j1)
    return hcat(j1, j2, j3), a, b, norm(a), norm(n)
end

"""
    element_frame(x, sa, sb, ∇N) -> T

Frame of the node positions `x`: the provisional frame of [`element_frame`](@ref)`(x, sa, sb)`
with its in-plane axes rotated by the polar-decomposition angle of the in-plane deformation
gradient `F = Σₐ x̄ₐ ⊗ ∇Nₐ`, so that the deformational displacements carry no mean rotation.
"""
function element_frame(x, sa, sb, ∇N)
    Tp = element_frame(x, sa, sb)[1]
    j1 = Tp[:, 1]; j2 = Tp[:, 2]; j3 = Tp[:, 3]
    c = _centroid(x)
    F11 = zero(eltype(j1)); F12 = F11; F21 = F11; F22 = F11
    @inbounds for a in eachindex(x)
        r = x[a] - c
        x1 = dot(j1, r); x2 = dot(j2, r)
        F11 += x1 * ∇N[a][1]; F12 += x1 * ∇N[a][2]
        F21 += x2 * ∇N[a][1]; F22 += x2 * ∇N[a][2]
    end
    ψ = atan(F21 - F12, F11 + F22)
    cψ = cos(ψ); sψ = sin(ψ)
    return hcat(cψ * j1 + sψ * j2, -sψ * j1 + cψ * j2, j3)
end

@inline _centroid(x) = sum(x) / length(x)

"""
    CorotationalReference(X, sa, sb)

Initial frame `T0`, initial local node positions `x0` (relative to the centroid) and centroid
shape function gradients `∇N` of an element with node positions `X`, by the same expressions as
[`corotational_kinematics!`](@ref), so that at zero displacement the deformational displacements
are exactly zero.
"""
struct CorotationalReference
    T0::Mat3
    x0::Vector{Vec3}
    ∇N::Vector{SVector{2,Float64}}
end

function CorotationalReference(X::NTuple{N,Vec3}, sa, sb) where {N}
    Tp = element_frame(X, sa, sb)[1]
    c0 = _centroid(X)
    ∇N = reference_gradients([SVector(dot(Tp[:, 1], X[a] - c0), dot(Tp[:, 2], X[a] - c0)) for a in eachindex(X)])
    T0 = element_frame(X, sa, sb, ∇N)
    return CorotationalReference(T0, [T0' * (X[a] - c0) for a in eachindex(X)], ∇N)
end

"""
    frame_spin_gradient!(G, x, sa, sb, ∇N) -> T

Frame `T` of the node positions `x` (the aligned frame of [`element_frame`](@ref)`(x, sa, sb, ∇N)`)
and its spatial spin gradient `G` (3 × 3n) in local components: `δω̄_T = G δx` for nodal position
increments `δx` (global components). The spin of the aligned frame is the spin of the provisional
frame plus the increment of the polar angle ψ about the normal.
"""
function frame_spin_gradient!(G::Matrix{Float64}, x, sa, sb, ∇N)
    Tp, a, b, na, nn = element_frame(x, sa, sb)
    j1 = Tp[:, 1]; j2 = Tp[:, 2]; j3 = Tp[:, 3]
    # spin gradient of the provisional frame
    r1a = -cross(b, j2) / nn; r1b = -cross(j2, a) / nn    # ω̄₁ = j3·δj2 = −j2·δn/|n|
    r2a = cross(b, j1) / nn                                # ω̄₂ = j1·δj3 = j1·δn/|n|
    r3a = j2 / na                                          # ω̄₃ = j2·δj1 = j2·δa/|a|
    n = length(x)
    @inbounds for k in 1:n
        g1 = sa[k] * r1a + sb[k] * r1b
        g2 = sa[k] * r2a
        g3 = sa[k] * r3a
        for c in 1:3
            G[1, 3(k-1)+c] = g1[c]; G[2, 3(k-1)+c] = g2[c]; G[3, 3(k-1)+c] = g3[c]
        end
    end
    # polar angle ψ of the in-plane deformation gradient F = Σₐ x̄ₐ ⊗ ∇Nₐ in the provisional frame
    c = _centroid(x)
    xb = ntuple(a -> Tp' * (x[a] - c), n)
    F11 = 0.0; F12 = 0.0; F21 = 0.0; F22 = 0.0
    @inbounds for a in 1:n
        F11 += xb[a][1] * ∇N[a][1]; F12 += xb[a][1] * ∇N[a][2]
        F21 += xb[a][2] * ∇N[a][1]; F22 += xb[a][2] * ∇N[a][2]
    end
    A = F11 + F22; B = F21 - F12
    ψ = atan(B, A)
    # δψ = (A δB − B δA) / (A² + B²) with δx̄ₐ = Tpᵀ(δxₐ − δc) + (Tpᵀ δω_p) × x̄ₐ. In the components of
    # the aligned frame the in-plane spin of the provisional frame is rotated by ψ, and δψ is added
    # about the normal.
    den = A^2 + B^2
    cψ = cos(ψ); sψ = sin(ψ)
    @inbounds for k in 1:3n
        kb = (k + 2) ÷ 3; kc = (k - 1) % 3 + 1
        w1 = G[1, k]; w2 = G[2, k]; w3 = G[3, k]
        δA = 0.0; δB = 0.0
        for a in 1:n
            e = (a == kb ? 1.0 : 0.0) - 1 / n
            δx1 = -xb[a][3] * w2 + xb[a][2] * w3 + j1[kc] * e
            δx2 = xb[a][3] * w1 - xb[a][1] * w3 + j2[kc] * e
            δA += δx1 * ∇N[a][1] + δx2 * ∇N[a][2]
            δB += δx2 * ∇N[a][1] - δx1 * ∇N[a][2]
        end
        G[1, k] = cψ * w1 + sψ * w2
        G[2, k] = -sψ * w1 + cψ * w2
        G[3, k] = w3 + (A * δB - B * δA) / den
    end
    return hcat(cψ * j1 + sψ * j2, -sψ * j1 + cψ * j2, j3)
end

function frame_spin_gradient(x, cr::CorotationalReference, sa, sb)
    G = zeros(3, 3length(x))
    T = frame_spin_gradient!(G, x, sa, sb, cr.∇N)
    return T, G
end

"""
    CorotationalWorkspace(nnodes, sa, sb)

Buffers of the corotational transformation of one element with `nnodes` nodes and the frame
coefficients `sa`, `sb`: the deformational displacements `d` (6 nnodes, nodal block order), the
current frame `T`, the projector `P`, the rigid-motion gradient `G` (6 × 6 nnodes, local
components), the nodal rotation maps and the dense temporaries.
"""
mutable struct CorotationalWorkspace
    nn::Int
    sa::Vector{Float64}
    sb::Vector{Float64}
    T::Mat3
    xbar::Vector{Vec3}        # current local positions relative to the centroid
    θbar::Vector{Vec3}        # deformational rotation vectors
    θg::Vector{Vec3}          # global nodal rotation vectors
    Hinv::Vector{Mat3}        # H(θ̄ₐ)⁻¹
    Hg::Vector{Mat3}          # H(θₐ)
    Gω::Matrix{Float64}       # 3×3nn frame spin gradient, global increments
    d::Vector{Float64}        # 6nn
    P::Matrix{Float64}        # 6nn×6nn
    G::Matrix{Float64}        # 6×6nn
    Tb::Matrix{Float64}       # block diagonal of T
    Hb::Matrix{Float64}       # block diagonal of I, Hinvₐ (then of I, Hgₐ)
    fH::Vector{Float64}
    fP::Vector{Float64}
    fw::Vector{Float64}
    KH::Matrix{Float64}
    KP::Matrix{Float64}
    t1::Matrix{Float64}
    t2::Matrix{Float64}
    FP::Matrix{Float64}       # 3×6nn  Σₐ skew(n̄ₐ) P[uₐ, :]
end

function CorotationalWorkspace(nn::Integer, sa, sb)
    length(sa) == nn && length(sb) == nn || throw(ArgumentError("one frame coefficient per node"))
    m = 6nn
    return CorotationalWorkspace(nn, collect(Float64, sa), collect(Float64, sb), one(Mat3),
        [zero(Vec3) for _ in 1:nn], [zero(Vec3) for _ in 1:nn], [zero(Vec3) for _ in 1:nn],
        [one(Mat3) for _ in 1:nn], [one(Mat3) for _ in 1:nn], zeros(3, 3nn),
        zeros(m), zeros(m, m), zeros(6, m), zeros(m, m), zeros(m, m), zeros(m), zeros(m), zeros(m),
        zeros(m, m), zeros(m, m), zeros(m, m), zeros(m, m), zeros(3, m))
end

@inline function _set_block!(A, i, j, B::StaticMatrix{3,3})
    @inbounds for c in 1:3, r in 1:3
        A[i+r-1, j+c-1] = B[r, c]
    end
    return A
end

@inline _block(A, i, j) = @inbounds SMatrix{3,3,Float64,9}(A[i, j], A[i+1, j], A[i+2, j], A[i, j+1], A[i+1, j+1], A[i+2, j+1],
                                                           A[i, j+2], A[i+1, j+2], A[i+2, j+2])

@inline _vec3(v, i) = @inbounds Vec3(v[i], v[i+1], v[i+2])

"""
    corotational_kinematics!(cw, cr, X, ug; tangent = true)

Deformational displacements `cw.d` of the element with the [`CorotationalReference`](@ref) `cr`
for the current global positions `X + u` and the global nodal displacements/rotation vectors `ug`
(nodal block order). With `tangent = true` the
projector `cw.P`, the gradient `cw.G` and the rotation maps are formed as well.
"""
function corotational_kinematics!(cw::CorotationalWorkspace, cr::CorotationalReference, X, ug::AbstractVector;
                                  tangent::Bool = true)
    nn = cw.nn
    T0 = cr.T0; x0 = cr.x0
    x = ntuple(a -> X[a] + _vec3(ug, 6 * (a - 1) + 1), nn)
    T = tangent ? frame_spin_gradient!(cw.Gω, x, cw.sa, cw.sb, cr.∇N) : element_frame(x, cw.sa, cw.sb, cr.∇N)
    c = _centroid(x)
    cw.T = T
    unrotated = T == T0
    d = cw.d
    @inbounds for a in 1:nn
        xb = T' * (x[a] - c)
        cw.xbar[a] = xb
        ub = xb - x0[a]
        θa = _vec3(ug, 6 * (a - 1) + 4)
        cw.θg[a] = θa
        Ra = rotation_matrix(θa)
        θb = rotation_vector(unrotated ? Ra : T' * Ra * T0)
        cw.θbar[a] = θb
        o = 6 * (a - 1)
        d[o+1] = ub[1]; d[o+2] = ub[2]; d[o+3] = ub[3]
        d[o+4] = θb[1]; d[o+5] = θb[2]; d[o+6] = θb[3]
    end
    tangent || return cw
    # rotation maps and block matrices
    fill!(cw.Tb, 0.0); fill!(cw.Hb, 0.0)
    @inbounds for a in 1:nn
        cw.Hinv[a] = spin_map_inv(cw.θbar[a])
        cw.Hg[a] = spin_map(cw.θg[a])
        o = 6 * (a - 1)
        _set_block!(cw.Tb, o + 1, o + 1, T); _set_block!(cw.Tb, o + 4, o + 4, T)
        _set_block!(cw.Hb, o + 1, o + 1, one(Mat3)); _set_block!(cw.Hb, o + 4, o + 4, cw.Hinv[a])
    end
    # G (6×6nn, local): centroid translation and frame spin for local nodal increments
    G = cw.G
    fill!(G, 0.0)
    @inbounds for a in 1:nn
        o = 6 * (a - 1)
        for k in 1:3
            G[k, o+k] = 1 / nn
        end
        _set_block!(G, 4, o + 1, _block(cw.Gω, 1, 3a - 2) * T)
    end
    # P = I − S G, S_a = [I −skew(x̄ₐ); 0 I]
    P = cw.P
    copyto!(P, I)
    @inbounds for a in 1:nn
        o = 6 * (a - 1)
        Sx = skew(cw.xbar[a])
        for j in 1:6nn
            g1 = G[1, j]; g2 = G[2, j]; g3 = G[3, j]; w1 = G[4, j]; w2 = G[5, j]; w3 = G[6, j]
            P[o+1, j] -= g1 - (Sx[1, 1] * w1 + Sx[1, 2] * w2 + Sx[1, 3] * w3)
            P[o+2, j] -= g2 - (Sx[2, 1] * w1 + Sx[2, 2] * w2 + Sx[2, 3] * w3)
            P[o+3, j] -= g3 - (Sx[3, 1] * w1 + Sx[3, 2] * w2 + Sx[3, 3] * w3)
            P[o+4, j] -= w1; P[o+5, j] -= w2; P[o+6, j] -= w3
        end
    end
    return cw
end

"""
    corotational_transform!(f, K, fe, ke, cw)

Global internal force `f` and consistent tangent `K` (nodal block order, conjugate to the
translations and rotation vectors) from the core element's local force `fe` and tangent `ke` at
the deformational displacements of the last [`corotational_kinematics!`](@ref).
"""
function corotational_transform!(f, K, fe, ke, cw::CorotationalWorkspace)
    nn = cw.nn; m = 6nn
    fH = cw.fH; KH = cw.KH; P = cw.P; G = cw.G; t1 = cw.t1; t2 = cw.t2
    # f̄_H = Hinvᵀ f̄,  K̄_H = Hinvᵀ K̄ Hinv + Λ Hinv
    copyto!(fH, fe)
    mul!(t1, ke, cw.Hb); mul!(KH, cw.Hb', t1)
    @inbounds for a in 1:nn
        o = 6 * (a - 1)
        m̄ = _vec3(fe, o + 4)
        mH = cw.Hinv[a]' * m̄
        fH[o+4] = mH[1]; fH[o+5] = mH[2]; fH[o+6] = mH[3]
        ΛH = dspin_map_invT(cw.θbar[a], m̄) * cw.Hinv[a]
        for c in 1:3, r in 1:3
            KH[o+3+r, o+3+c] += ΛH[r, c]
        end
    end
    # projected force and material part
    fP = cw.fP
    mul!(fP, P', fH)
    KP = cw.KP
    mul!(t1, KH, P); mul!(KP, P', t1)
    # projector geometric term Gᵀ 𝔽 P with 𝔽[4:6, uₐ] = skew(n̄ₐ) of the unprojected force
    FP = cw.FP
    fill!(FP, 0.0)
    @inbounds for a in 1:nn
        o = 6 * (a - 1)
        Sn = skew(_vec3(fH, o + 1))
        for j in 1:m
            p1 = P[o+1, j]; p2 = P[o+2, j]; p3 = P[o+3, j]
            FP[1, j] += Sn[1, 1] * p1 + Sn[1, 2] * p2 + Sn[1, 3] * p3
            FP[2, j] += Sn[2, 1] * p1 + Sn[2, 2] * p2 + Sn[2, 3] * p3
            FP[3, j] += Sn[3, 1] * p1 + Sn[3, 2] * p2 + Sn[3, 3] * p3
        end
    end
    @inbounds for j in 1:m, i in 1:m
        KP[i, j] += G[4, i] * FP[1, j] + G[5, i] * FP[2, j] + G[6, i] * FP[3, j]
    end
    # rotational geometric term −F_nm G_ω with the projected force
    @inbounds for a in 1:nn
        o = 6 * (a - 1)
        Sn = skew(_vec3(fP, o + 1)); Sm = skew(_vec3(fP, o + 4))
        for j in 1:m
            w1 = G[4, j]; w2 = G[5, j]; w3 = G[6, j]
            for r in 1:3
                KP[o+r, j] -= Sn[r, 1] * w1 + Sn[r, 2] * w2 + Sn[r, 3] * w3
                KP[o+3+r, j] -= Sm[r, 1] * w1 + Sm[r, 2] * w2 + Sm[r, 3] * w3
            end
        end
    end
    # to the global frame (spin variables)
    fw = cw.fw
    mul!(fw, cw.Tb, fP)
    mul!(t1, KP, cw.Tb'); mul!(t2, cw.Tb, t1)
    # spin variables → rotation vectors
    copyto!(f, fw)
    fill!(cw.Hb, 0.0)
    @inbounds for a in 1:nn
        o = 6 * (a - 1)
        mw = _vec3(fw, o + 4)
        mv = cw.Hg[a]' * mw
        f[o+4] = mv[1]; f[o+5] = mv[2]; f[o+6] = mv[3]
        _set_block!(cw.Hb, o + 1, o + 1, one(Mat3)); _set_block!(cw.Hb, o + 4, o + 4, cw.Hg[a])
    end
    mul!(t1, t2, cw.Hb); mul!(K, cw.Hb', t1)
    @inbounds for a in 1:nn
        o = 6 * (a - 1)
        L = dspin_map_T(cw.θg[a], _vec3(fw, o + 4))
        for c in 1:3, r in 1:3
            K[o+3+r, o+3+c] += L[r, c]
        end
    end
    return f, K
end
