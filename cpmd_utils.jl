module CPMDUtils

using LinearAlgebra
using DFTK
using StaticArrays
using Printf


export shake, rattle, vv_step

function shake(ψn, ψ; etol=1e-14, max_iter=100)
    """
    Impose orthonormality constraints by a fixed point method.
    Following "Integrating the Car–Parrinello equations. I. Basic integration techniques" by Tuckerman & Parrinello (T&P)

    Arguments:
    ψn - Unconstrained orbitals proposed by velocity-verlet 
    ψ  - Orbitals from previous step

    Returns:
    ψp - Orbitals that are orthonormal within tolerance etol
    Xψ - Product of scaled Lagrange multipliers (X) times previous step orbitals (ψ)
         Used in rattle.
    """
    A = ψn' * ψn
    B = ψ' * ψn
    n = size(A, 1)
    Id = Matrix{eltype(A)}(I, n, n)
    
    # Fix point iteration
    Xn = 0.5 .* (Id .- A)                    # initial guess (eq. 4.6)
    for it in 0:max_iter
        Xn = 0.5 .* (Id - A + Xn * (Id - B) + (Id - B') * Xn - (Xn * Xn)) # proposed LM (eq. 4.5)
        Xψ = ψ * Xn'
        ψp = ψn + Xψ                           # proposed orbitals (eq. 4.3)
        err = maximum(abs.(ψp' * ψp .- Id))
        if err < etol
            println("SHAKE converged in ", it," iterations. \n" ,"Error Shake: ",  err)
            return ψp, Xψ
        end
    end
    error("SHAKE failed to converge, reached max iterations")
end

function rattle(ψdotn, ψn, Xψ, dt)
    """
    Impose contraints in EDOFs velocities. Following T&P

    Arguments:
    ψdotn - Unconstrained EDOFs velocities proposed by velocity-verlet
    ψn    - Constrained orbitals
    Xψ    - Position-LMs times previous step orbitals
    dt    - dt

    Returns:
    ψdotn - Constrained EDOFs velocities
    """
    ψdotn = ψdotn .+ Xψ ./ dt   # velocities with constrained positions (eq. 4.9) 
    C = ψn' * ψdotn
    Y = -0.5 .* (C + C')        # velocity-LMs (eq. 4.12)
    Yψ = ψn * Y'
    ψdotn = ψdotn + Yψ          # proposed EDOFs velocities (eq. 4.11)
    err = maximum(abs.(ψdotn' * ψn + ψn' * ψdotn))
    println("Error Rattle: ", err)
    return ψdotn
end

function vv_step(dt, R, V, F, M, ψ, ψdot, Hψ, μ, occupation, lattice, atoms, Ecut, kgrid, invL)

    """
    Velocity verlet step with RATTLE algorithm to impose constraints.

    Arguments
    R,V,F,M        - Ionic: cartesian positions & velocities & forces, mass vector
    ψ, ψdot, Hψ, μ - Electronic: orbitals, velocities, forces, fictitious mass
    occupation, lattice, atoms, Ecut, kgrid - use in model_DFT, PlaneWaveBasis, compute_density functions
    invL - Inverse lattice matrix to convert to reduced coordinates
    """

    # 1. Compute next positions for the unconstrained system (Rn,ψn)
    # from previous positions and velocities (R, V, ψ, ψdot)
    Rn = similar(R)
    for i in eachindex(R)
        Rn[i] = R[i] + V[i]*dt + 0.5 * ( F[i] / M[i] ) * (dt^2) 
    end
    ψn = ψ[1] .+ ψdot[1] .* dt .- 0.5 .* (Hψ .* occupation[1]').* dt^2 ./ μ 
    
    # 2. Impose orthonormality constraints on ψn
    ψn, Xψ = shake(ψn, ψ[1])

    # 3. Compute the new forces (Fn, Hψn) with the system at positions (Rn, ψn)
    Sn = [invL * Rn[i] for i in eachindex(Rn)]
    Sn = [mod.(s, 1.0) for s in Sn]   # wrap to [0,1)
    #Rn = [L * s for s in Sn]
    model_n = model_DFT(lattice, atoms, Sn; functionals=LDA())
    basis_n = PlaneWaveBasis(model_n; Ecut, kgrid)
    ψn_k = [ψn]
    ρn = compute_density(basis_n, ψn_k, occupation)
    energies_n, ham_n = energy_hamiltonian(basis_n, ψn_k, occupation; ρ=ρn)
    Hψn = ham_n.blocks[1] * ψn_k[1]
    Fn = compute_forces_cart(basis_n, ψn_k, occupation; ρ=ρn)

    # 4. Compute unconstrained velocities (Vn, ψdotn) 
    # from previous velocities & forces (V, F, ψdot, Hψ) and new forces (Fn, Hψn)
    Vn = similar(V)
    for i in eachindex(V)
        Vn[i] = V[i] + 0.5 * (F[i] + Fn[i]) / M[i] * dt
    end
    ψdotn = ψdot[1] .- 0.5 .* ((Hψ .+ Hψn).* occupation[1]') ./ μ .* dt

    # 5. Impose velocity-constraints in ψdotn
    ψdotn = rattle(ψdotn, ψn, Xψ, dt)

    return Rn, Vn, Fn, ψn, ψdotn, Hψn, energies_n
end 

function vv_bomd_step(dt, R, V, F, M, lattice, atoms, Ecut, kgrid, invL, tol)
    
    Rn = similar(R)
    for i in eachindex(R)
        Rn[i] = R[i] + V[i]*dt + 0.5 * ( F[i] / M[i] ) * (dt^2)
    end
    
    Sn = [invL * Rn[i] for i in eachindex(Rn)]
    Sn = [mod.(s, 1.0) for s in Sn]   # wrap to [0,1)
    model_n = model_DFT(lattice, atoms, Sn; functionals=LDA())
    basis_n = PlaneWaveBasis(model_n; Ecut, kgrid)
    
    scfres_n = self_consistent_field(basis_n, tol=tol, callback=identity)

    Fn = compute_forces_cart(scfres_n)

    Vn = similar(V)
    for i in eachindex(V)
        Vn[i] = V[i] + 0.5 * dt * (F[i] + Fn[i]) / M[i]
    end
    
    energies_n = scfres_n.energies
    
    ρn = compute_density(basis_n, scfres_n.ψ, scfres_n.occupation)
    energies_n, ham_n = energy_hamiltonian(basis_n, scfres_n.ψ, scfres_n.occupation; ρ=ρn)

    pot2 = energies_n.total
    

    return Rn, Vn, Fn, energies_n, pot2
    
end
    
    
    
function boltzmann_velocities(m, T; remove_com=true)
    """
    Generate Maxwell-Boltzmann distributed velocities at temperature T.
    
    Arguments:
    - m: vector of masses (length Natoms)
    - T: temperature in Kelvin
    - remove_com: if true (default), remove center-of-mass velocity
    
    Returns:
    - V: velocity matrix (Natoms × 3)
    """
    
    kT = T * 3.16532e-6  # Convert K to Hartree
    @info "Initial ionic temperature: $T K (kT = $kT Hartree)"
    
    # Generate velocities from Maxwell-Boltzmann distribution
    factors = sqrt.(kT ./ m)  # σ = √(kT/m)
    V = randn(length(m), 3) .* factors
    
    # Remove center-of-mass velocity if requested
    if remove_com
        P = sum(m[i] * V[i, :] for i in eachindex(m))  # Total momentum
        M = sum(m)                                      # Total mass
        V .-= (P / M)'                                  # Remove COM velocity
        
        # Verify COM velocity is zero
        com_vel = sum(m[i] * V[i, :] for i in eachindex(m)) / M
        @debug "Center-of-mass velocity after removal: $com_vel"
    end
    return V
end

function write_xyz(filename,R_hist;species= nothing)
    natoms = length(R_hist[1])
    # default: all Si
    sp = species === nothing ? fill("Si", natoms) : collect(species)

    open(filename, "w") do io
        for (t, R) in enumerate(R_hist)
            println(io, natoms)
            @printf(io, "frame = %d \n",t-1, )
            for i in 1:natoms
                @printf(io, "%s  %.10f  %.10f  %.10f\n", sp[i], R[i]...)
            end
        end
    end
end

function compute_vacf(vel_hist, τ_max)
    N = length(vel_hist)
    vacf = zeros(Float64, τ_max)
    
    for τ in 0:τ_max-1
        sum_corr = 0.0
        count = 0
        
        for t in 1:N-τ
            v_later = vel_hist[t+τ]
            v_earlier = vel_hist[t]
            
            # dot() works for both:
            # - Matrix{ComplexF64}: sums over all orbital coefficients
            # - Vector{SVector{3,Float64}}: sums over all atoms (3D dot products)
            corr = dot(v_later, v_earlier)
            sum_corr += real(corr)
            count += 1
        end
        
        vacf[τ+1] = sum_corr / count
    end
    
    return vacf
end




end