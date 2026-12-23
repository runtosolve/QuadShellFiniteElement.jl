# Tests of the corotational formulation (corotational.jl): the rotation maps, the frame spin
# gradient, invariance and consistency of one element, and large-rotation benchmarks of a
# cantilever strip against the elastica.

using QuadShellFiniteElement, Ferrite, LinearAlgebra, StaticArrays, Random, Test
const TS = QuadShellFiniteElement

function strip_grid(L, b, nx, ny)
    nodes = [Ferrite.Node(Ferrite.Vec(L * i / nx, b * j / ny, 0.0)) for j in 0:ny for i in 0:nx]
    id(i, j) = j * (nx + 1) + i + 1
    cells = [Ferrite.Quadrilateral((id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1))) for j in 0:ny-1 for i in 0:nx-1]
    return Ferrite.Grid(cells, nodes)
end

function shell_dofhandler(grid)
    ip = Lagrange{RefQuadrilateral,1}()
    dh = DofHandler(grid); add!(dh, :u, ip^3); add!(dh, :θ, ip^3); close!(dh)
    return dh
end

function global_dof(dh, n, field, comp)
    for cell in CellIterator(dh), (i, nn) in enumerate(cell.nodes)
        nn == n && return celldofs(cell)[field == :u ? 3(i - 1) + comp : 12 + 3(i - 1) + comp]
    end
    error("node not found")
end

unit3(k) = SVector{3}(ntuple(j -> j == k ? 1.0 : 0.0, 3))

@testset "rotation maps" begin
    Random.seed!(11)
    h = 1e-6
    for φ in (1e-7, 1e-3, 0.5, 2.0, 3.0, π - 1e-4)
        n = normalize(SVector(randn(3)...)); θ = φ * n
        R = TS.rotation_matrix(θ)
        @test R' * R ≈ I atol = 1e-13
        @test TS.rotation_vector(R) ≈ θ atol = 1e-9
        @test TS.spin_map_inv(θ) * TS.spin_map(θ) ≈ I atol = 1e-12
        # δω = H δθ: the spin of R(θ + δθ) R(θ)ᵀ
        δ = SVector(randn(3)...)
        ω = TS.rotation_vector(TS.rotation_matrix(θ + h * δ) * TS.rotation_matrix(θ - h * δ)') / (2h)
        @test ω ≈ TS.spin_map(θ) * δ atol = 1e-7
        m = SVector(randn(3)...)
        LT = hcat([(TS.spin_map(θ + h * unit3(k))' * m - TS.spin_map(θ - h * unit3(k))' * m) / (2h) for k in 1:3]...)
        @test TS.dspin_map_T(θ, m) ≈ LT atol = 1e-6
        LiT = hcat([(TS.spin_map_inv(θ + h * unit3(k))' * m - TS.spin_map_inv(θ - h * unit3(k))' * m) / (2h) for k in 1:3]...)
        @test TS.dspin_map_invT(θ, m) ≈ LiT atol = 1e-6
    end
    @test TS.rotation_vector(one(SMatrix{3,3,Float64,9})) == zeros(3)
end

@testset "frame: polar alignment and spin gradient" begin
    Random.seed!(12)
    h = 1e-6
    for _ in 1:3
        # a reference element and a deformed one
        X = ntuple(a -> SVector(randn(3)...), 4)
        cr = TS.CorotationalReference(X, TS.FRAME_A, TS.FRAME_B)
        @test cr.T0 ≈ TS.calculation_rotation_matrix([Ferrite.Vec(X[a].data) for a in 1:4])
        @test TS.element_frame(X, TS.FRAME_A, TS.FRAME_B, cr.∇N) == cr.T0          # bitwise
        @test sum(cr.x0[a] * cr.∇N[a]' for a in 1:4)[1:2, 1:2] ≈ I atol = 1e-12    # F = I
        x = ntuple(a -> X[a] + 0.3 * SVector(randn(3)...), 4)
        T, G = TS.frame_spin_gradient(x, cr, TS.FRAME_A, TS.FRAME_B)
        @test T' * T ≈ I atol = 1e-13
        c = sum(x) / 4
        F = sum((T' * (x[a] - c))[1:2] * cr.∇N[a]' for a in 1:4)
        @test F[1, 2] ≈ F[2, 1] atol = 1e-12                       # no mean rotation left
        @test F[1, 1] + F[2, 2] > 0
        δx = randn(12)
        xp = ntuple(a -> x[a] + h * SVector(δx[3a-2:3a]...), 4)
        xm = ntuple(a -> x[a] - h * SVector(δx[3a-2:3a]...), 4)
        W = (TS.element_frame(xp, TS.FRAME_A, TS.FRAME_B, cr.∇N) - TS.element_frame(xm, TS.FRAME_A, TS.FRAME_B, cr.∇N)) / (2h) * T'
        @test norm(W + W') < 1e-7                       # a spin
        @test T' * SVector(W[3, 2], W[1, 3], W[2, 1]) ≈ G * δx atol = 1e-7
    end
end

# one element: global vector in Ferrite order from nodal translations and rotation vectors
function nodal_vector(us, θs)
    u = zeros(24)
    for a in 1:4, k in 1:3
        u[3(a-1)+k] = us[a][k]; u[12+3(a-1)+k] = θs[a][k]
    end
    return u
end

function reset_states!(model)
    for el in model.elements
        for s in eachindex(el.states)
            el.states[s] = TS.LayerState(); el.pending[s] = TS.LayerState()
        end
        fill!(el.α, 0.0); fill!(el.d_last, 0.0); fill!(el.rα, 0.0); fill!(el.Kαd, 0.0); fill!(el.Kαα_inv, 0.0)
    end
end

# repeated evaluations until the bubble dofs have converged, so that the condensed tangent is
# consistent with the force
function evaluate_element(model, u; n = 40)
    K = allocate_matrix(model.dh); f = zeros(24)
    reset_states!(model)
    for _ in 1:n
        TS.assemble_internal!(K, f, model, u)
    end
    return f, Matrix(K)
end

@testset "one element: rigid motion, covariance and consistent tangent" begin
    Random.seed!(13)
    E = 29500.0; ν = 0.3; t = 0.0346
    elastic = TS.ShellSection(TS.J2PlaneStress(E, ν, TS.IsotropicHardening(1e9)), t; nlayers = 3)
    plastic = TS.ShellSection(TS.J2PlaneStress(E, ν, TS.IsotropicHardening(33.0, 500.0)), t; nlayers = 5)
    θr = SVector(0.9, -1.3, 0.6); Rr = TS.rotation_matrix(θr); tr = SVector(1.0, -2.0, 0.5)
    for (warp, tol_tangent) in ((0.0, 2e-6), (0.03, 3e-4))
        nodes = [Ferrite.Node(Ferrite.Vec(0.0, 0.0, 0.0)), Ferrite.Node(Ferrite.Vec(0.5, 0.02, warp)),
                 Ferrite.Node(Ferrite.Vec(0.52, 0.45, -0.7warp)), Ferrite.Node(Ferrite.Vec(-0.03, 0.5, 0.3warp))]
        grid = Ferrite.Grid([Ferrite.Quadrilateral((1, 2, 3, 4))], nodes)
        dh = shell_dofhandler(grid)
        X = [SVector(n.x.data) for n in nodes]
        model = TS.PlasticShellModel(dh, elastic)

        # a finite rigid motion gives no force
        u_rigid = nodal_vector([Rr * X[a] + tr - X[a] for a in 1:4], [θr for a in 1:4])
        f, K = evaluate_element(model, u_rigid)
        @test norm(f) < 1e-11 * E * t
        f0, _ = evaluate_element(TS.PlasticShellModel(dh, elastic; corotational = false), u_rigid)
        @test norm(f0) > 1e-2 * E * t                   # the total Lagrangian element is not invariant

        # a small deformation followed by the rigid motion gives the rotated force (spin form)
        ud = [1e-3 * SVector(randn(3)...) for a in 1:4]; θd = [1e-3 * SVector(randn(3)...) for a in 1:4]
        fd, _ = evaluate_element(model, nodal_vector(ud, θd))
        θc = [TS.rotation_vector(Rr * TS.rotation_matrix(θd[a])) for a in 1:4]
        uc = [Rr * (X[a] + ud[a]) + tr - X[a] for a in 1:4]
        fc, Kc = evaluate_element(model, nodal_vector(uc, θc))
        spin_form(f, θs) = begin
            g = copy(f)
            for a in 1:4
                r = 12+3(a-1)+1:12+3a
                g[r] = TS.spin_map(θs[a])' \ f[r]
            end
            g
        end
        Rb = zeros(24, 24)
        for a in 1:4
            Rb[3(a-1)+1:3a, 3(a-1)+1:3a] = Rr; Rb[12+3(a-1)+1:12+3a, 12+3(a-1)+1:12+3a] = Rr
        end
        @test spin_form(fc, θc) ≈ Rb * spin_form(fd, θd) rtol = 1e-10

        # consistent tangent at the rotated, slightly deformed state: central differences of the
        # force. Exact to second order in the deformation for a flat element; for a warped element
        # the dropped self-equilibrium term is first order.
        for (sec, tol) in ((elastic, tol_tangent), (plastic, max(tol_tangent, 1e-4)))
            model = TS.PlasticShellModel(dh, sec)
            u = nodal_vector(uc, θc)
            f, K = evaluate_element(model, u)
            h = 1e-6
            Kfd = similar(K)
            for j in 1:24
                up = copy(u); up[j] += h; um = copy(u); um[j] -= h
                Kfd[:, j] = (evaluate_element(model, up)[1] - evaluate_element(model, um)[1]) / (2h)
            end
            @test norm(K - Kfd) / norm(K) < tol
        end
    end
end

# cantilever strip L × b × t with ν = 0, clamped at x = 0, kept in cylindrical bending
function cantilever(nx; L = 10.0, b = 1.0, t = 0.1, E = 1e4)
    grid = strip_grid(L, b, nx, 1)
    dh = shell_dofhandler(grid)
    sec = TS.ShellSection(TS.J2PlaneStress(E, 0.0, TS.IsotropicHardening(1e9)), t; nlayers = 3)
    tol = 1e-8
    root = Set(i for (i, n) in enumerate(grid.nodes) if abs(n.x[1]) < tol)
    tip = [i for (i, n) in enumerate(grid.nodes) if abs(n.x[1] - L) < tol]
    allnodes = Set(1:getnnodes(grid))
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, root, (x, t_) -> [0.0, 0.0, 0.0], [1, 2, 3]))
    add!(ch, Dirichlet(:θ, root, (x, t_) -> [0.0, 0.0, 0.0], [1, 2, 3]))
    add!(ch, Dirichlet(:u, allnodes, (x, t_) -> [0.0], [2]))
    add!(ch, Dirichlet(:θ, allnodes, (x, t_) -> [0.0, 0.0], [1, 3]))
    close!(ch)
    dofs = (w = [global_dof(dh, n, :u, 3) for n in tip], u = [global_dof(dh, n, :u, 1) for n in tip],
            θ = [global_dof(dh, n, :θ, 2) for n in tip])
    return (; grid, dh, sec, ch, dofs, L, EI = E * b * t^3 / 12)
end

function tip_response(c, F; corotational = true, Δt = 0.05)
    model = TS.PlasticShellModel(c.dh, c.sec; corotational)
    hist = TS.solve_nonlinear(model, c.ch; f_ext = t_ -> t_ .* F, Δt, Δt_max = Δt, rtol = 1e-9)
    u = hist.u
    return (; w = -sum(u[c.dofs.w]) / 2, u = -sum(u[c.dofs.u]) / 2, θ = -sum(u[c.dofs.θ]) / 2,
            iterations = maximum(hist.iterations), converged = hist.converged)
end

# the elastica of a cantilever with a dead tip load, λ = P L² / EI, by shooting on the tip abscissa
function elastica(λ; m = 2000)
    function shoot(xt)
        x = 0.0; w = 0.0; θ = 0.0; h = 1 / m
        f(x, θ) = (cos(θ), sin(θ), λ * (xt - x))
        for _ in 1:m
            k1 = f(x, θ); k2 = f(x + h / 2 * k1[1], θ + h / 2 * k1[3])
            k3 = f(x + h / 2 * k2[1], θ + h / 2 * k2[3]); k4 = f(x + h * k3[1], θ + h * k3[3])
            x += h / 6 * (k1[1] + 2k2[1] + 2k3[1] + k4[1]); w += h / 6 * (k1[2] + 2k2[2] + 2k3[2] + k4[2])
            θ += h / 6 * (k1[3] + 2k2[3] + 2k3[3] + k4[3])
        end
        return x, w, θ
    end
    xt = 1.0
    for _ in 1:200
        xt = (xt + shoot(xt)[1]) / 2
    end
    x, w, θ = shoot(xt)
    return (; u = 1 - x, w, θ)
end

@testset "cantilever rolled into an arc by an end moment" begin
    c = cantilever(20)
    n = ndofs(c.dh)
    for (φ, tol) in ((π / 2, 1e-2), (π, 2.5e-2))
        F = zeros(n)
        for d in c.dofs.θ
            F[d] = -φ * c.EI / c.L / 2
        end
        r = tip_response(c, F)
        @test r.converged && r.iterations <= 8
        @test abs(r.w) ≈ c.L * (1 - cos(φ)) / φ rtol = tol
        @test r.u ≈ c.L * (1 - sin(φ) / φ) rtol = tol
        @test abs(r.θ) ≈ φ rtol = tol
    end
    # the mesh converges: half the error with twice the elements, at least
    φ = π
    c40 = cantilever(40)
    F = zeros(ndofs(c40.dh))
    for d in c40.dofs.θ
        F[d] = -φ * c40.EI / c40.L / 2
    end
    F20 = zeros(n)
    for d in c.dofs.θ
        F20[d] = -φ * c.EI / c.L / 2
    end
    e20 = abs(abs(tip_response(c, F20).θ) - φ); e40 = abs(abs(tip_response(c40, F).θ) - φ)
    @test e40 < 0.5 * e20
    # the total Lagrangian element is only valid for moderate rotations
    r = tip_response(c, F20; corotational = false)
    @test abs(abs(r.θ) - φ) > 0.5 * φ
end

@testset "cantilever elastica under a tip force (Mattiasson 1981)" begin
    c = cantilever(20)
    n = ndofs(c.dh)
    for λ in (1.0, 2.0, 5.0)
        ex = elastica(λ)
        F = zeros(n)
        for d in c.dofs.w
            F[d] = -λ * c.EI / c.L^2 / 2
        end
        r = tip_response(c, F)
        @test r.converged
        @test r.w / c.L ≈ ex.w rtol = 3e-3
        @test r.u / c.L ≈ ex.u rtol = 6e-3
        @test abs(r.θ) ≈ ex.θ rtol = 3e-3
        if λ == 1.0
            # Mattiasson (1981), Table 1
            @test ex.w ≈ 0.30172 atol = 2e-5
            @test ex.u ≈ 0.05643 atol = 2e-5
            @test ex.θ ≈ 0.46135 atol = 2e-5
            r0 = tip_response(c, F; corotational = false)
            @test abs(r0.w / c.L - ex.w) > 0.02                # 10 % error without corotation
        end
    end
end

@testset "a cantilever in space: the response rotates with the structure" begin
    # the same cantilever without the cylindrical-bending constraints (ν = 0), loaded by an
    # inclined tip force, solved in its own position and rigidly rotated: every nodal
    # translation rotates with the structure and every nodal rotation vector composes with it
    Random.seed!(14)
    L = 10.0; b = 1.0; t = 0.1; E = 1e4
    grid0 = strip_grid(L, b, 10, 1)
    θr = SVector(0.7, -0.4, 1.1); Rr = TS.rotation_matrix(θr)
    rotated = Ferrite.Grid(copy(grid0.cells), [Ferrite.Node(Ferrite.Vec((Rr * SVector(n.x.data)).data)) for n in grid0.nodes])
    sec = TS.ShellSection(TS.J2PlaneStress(E, 0.0, TS.IsotropicHardening(1e9)), t; nlayers = 3)
    EI = E * b * t^3 / 12
    P = Rr * SVector(0.0, 0.3, -1.0) * (1.5 * EI / L^2)
    function solve(grid, R, P)
        dh = shell_dofhandler(grid)
        root = Set(i for (i, n) in enumerate(grid0.nodes) if abs(n.x[1]) < 1e-8)
        tip = [i for (i, n) in enumerate(grid0.nodes) if abs(n.x[1] - L) < 1e-8]
        ch = ConstraintHandler(dh)
        add!(ch, Dirichlet(:u, root, (x, t_) -> [0.0, 0.0, 0.0], [1, 2, 3]))
        add!(ch, Dirichlet(:θ, root, (x, t_) -> [0.0, 0.0, 0.0], [1, 2, 3]))
        close!(ch)
        F = zeros(ndofs(dh))
        for n in tip, k in 1:3
            F[global_dof(dh, n, :u, k)] = P[k] / 2
        end
        model = TS.PlasticShellModel(dh, sec)
        hist = TS.solve_nonlinear(model, ch; f_ext = t_ -> t_ .* F, Δt = 0.1, Δt_max = 0.1, rtol = 1e-10)
        @test hist.converged
        us = [SVector(hist.u[global_dof(dh, n, :u, 1)], hist.u[global_dof(dh, n, :u, 2)], hist.u[global_dof(dh, n, :u, 3)]) for n in 1:getnnodes(grid)]
        θs = [SVector(hist.u[global_dof(dh, n, :θ, 1)], hist.u[global_dof(dh, n, :θ, 2)], hist.u[global_dof(dh, n, :θ, 3)]) for n in 1:getnnodes(grid)]
        return us, θs
    end
    u0, θ0 = solve(grid0, one(SMatrix{3,3,Float64,9}), Rr' * P)
    u1, θ1 = solve(rotated, Rr, P)
    @test maximum(norm(θ) for θ in θ0) > 0.3                 # a large rotation
    for n in eachindex(u0)
        @test u1[n] ≈ Rr * u0[n] atol = 1e-8 * L
        @test TS.rotation_matrix(θ1[n]) ≈ Rr * TS.rotation_matrix(θ0[n]) * Rr' atol = 1e-8
    end
end
