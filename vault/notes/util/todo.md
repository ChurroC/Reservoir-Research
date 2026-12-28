
First need to fix up notability to have the synced stuff proper notability
Also need to add the whitepaper from Danny
Also need to fix up zotero extensions
and how to link and connect better i guess
and rewrite v2 with nondimensionality

need to set up sandbox and plug in the papers I wrote and presentations there for school with the papers for myself

then just turn the mathplotlib animation librarty maybe name it somethign with blit?? since what were th eother optiosn caleld like mathplotloom
fuuhhhh did someone make somethign similar
https://nely-epfl.github.io/parallel-matplotlib-animation/
but I think mine is better on a basic note like how to set it up and stuff since we have the same api as mahtplot 
bruh he even uses ffmeg but also what do you even do thoguh he used a ranodm libraries kinda instead but still also I have process and threads
burh I have a dyanmic queu
anyways only way to settle is to comapre benchmarks

stupid ahh name but mathblitzanimate???

and in personal lit put my slides and stuff I've made or shoudl I keep on drive tbh




Pierre (1990) gives the exact mathematical criterion for when a 1D coupled chain flips from **globally talking** to **locally isolated**, using two dimensionless numbers:

- **Coupling ratio** $R = k_c / k$ (inter-cell coupling stiffness divided by nominal on-site/wall stiffness—the same idea as $\kappa$ in Seara's white paper).
    
- **Disorder strength** $\sigma$ (standard deviation of the fractional stiffness mistuning $\Delta f_i = (k_i - k)/k$).
    

His main result is that the **localization factor** $\gamma$ (how fast vibration amplitude decays exponentially per cell, $\vert{}u_N / \bar{F}\vert{} \sim e^{-\gamma N}$) is governed by the ratio $\sigma / R$:

### 1. Weak localization (σ/R<1\sigma / R < 1σ/R<1 — strong coupling)

- Waves propagate across the chain with only tiny exponential decay per site; at midband, Pierre finds γ≈σ2/(8R2)\gamma \approx \sigma^2 / (8 R^2)γ≈σ2/(8R2).
    
- For typical engineering sizes (like your 30-cell chain), energy still reaches distant sensors.
    

Pierre - WEAK AND STRONG VIBRATION LOCALIZATION IN DISORDERED STRUCTURES A STATISTICAL INVESTIGATION.pdf

### 2. Strong localization (σ/R>1\sigma / R > 1σ/R>1 — weak coupling relative to disorder)

- The inter-cell coupling acts only as a small perturbation on isolated, mistuned oscillators.
    
- The decay constant grows logarithmically as γmidband≈ln⁡(σ/R)+ln⁡3−1\gamma_{\text{midband}} \approx \ln(\sigma / R) + \ln\sqrt{3} - 1γmidband​≈ln(σ/R)+ln3![](data:image/svg+xml;utf8,<svg%20xmlns="http://www.w3.org/2000/svg"%20width="400em"%20height="1.08em"%20viewBox="0%200%20400000%201080"%20preserveAspectRatio="xMinYMin%20slice"><path%20d="M95,702c-2.7,0,-7.17,-2.7,-13.5,-8c-5.8,-5.3,-9.5,-10,-9.5,-14c0,-2,0.3,-3.3,1,-4c1.3,-2.7,23.83,-20.7,67.5,-54c44.2,-33.3,65.8,-50.3,66.5,-51c1.3,-1.3,3,-2,5,-2c4.7,0,8.7,3.3,12,10s173,378,173,378c0.7,0,35.3,-71,104,-213c68.7,-142,137.5,-285,206.5,-429c69,-144,104.5,-217.7,106.5,-221l0%20-0c5.3,-9.3,12,-14,20,-14H400000v40H845.2724s-225.272,467,-225.272,467s-235,486,-235,486c-2.7,4.7,-9,7,-19,7c-6,0,-10,-1,-12,-3s-194,-422,-194,-422s-65,47,-65,47zM834%2080h400000v40h-400000z"></path></svg>)​−1.
    
- In Pierre’s concrete example (R=0.01R = 0.01R=0.01, σ=3%\sigma = 3\%σ=3%), γ≈0.648\gamma \approx 0.648γ≈0.648, so by the **4th oscillator** only ~0.56% of the vibrational energy gets through—the rest is trapped near the driven cell.
    

Pierre - WEAK AND STRONG VIBRATION LOCALIZATION IN DISORDERED STRUCTURES A STATISTICAL INVESTIGATION.pdf

### Why that creates the double-edged sword in your reservoir

- **Good side (moderate σ/R\sigma / Rσ/R):** Reflections and mistuning split local frequencies and trap recent input history near each cell instead of letting it wash uniformly across the chain, giving `RidgeCV` more diverse, less collinear sensor signals.
    
- **Bad side (large σ/R\sigma / Rσ/R, strong localization):** Cells become effectively decoupled. If you inject the load at one subset of nodes (`target_nodes`) and read out across the chain, sensors more than a few cells away stop seeing the signal, starving the readout of cross-cell mixing and multi-step memory.
    
- **Key caveat from Pierre:** His model is **undamped and linear**, and he notes that damping can mask or mimic exponential localization decay—so in your `spring_rc` runs, strong `damping_val` and high `spread` can both produce a tight cone in your space-time plot for different physical reasons.
    

Pierre - WEAK AND STRONG VIBRATION LOCALIZATION IN DISORDERED STRUCTURES A STATISTICAL INVESTIGATION.pdf

In short, Pierre’s σ/R\sigma / Rσ/R ratio is a direct tuning knob you can compute in your code: using your wall stiffness as kkk, inter-cell stiffness as kck_ckc​, and stiffness spread as σ\sigmaσ, you can see whether your `disordered` run is actually sitting in the **weak-localization** (well-mixed), **transition** (σ/R≈1.5–3\sigma/R \approx 1.5\text{--}3σ/R≈1.5–3), or **strong-localization** (decoupled) regime.

Pierre - WEAK AND STRONG VIBRATION LOCALIZATION IN DISORDERED STRUCTURES A STATISTICAL INVESTIGATION.pdf













Control theory turns your intuition about sensor placement and Anderson localization into **rank and energy-transfer questions** on the reservoir’s state-space map.

In a linearized spring-mass lattice around an operating point, your simulation has the form:

$$x_{t+1} = A x_t + B u_t, \qquad y_t = C x_t$$

where $x_t$ stacks cell displacements and velocities (from `rec_nodes`), $u_t$ is the driving load (applied at `target_nodes` via `F_in`), and $y_t$ is the readout you approximate with `RidgeCV` (which effectively learns a linear decoder $w^\top y_t \approx \hat{z}_{t+\tau}$).

### 1. Controllability: Does the Input Actually Reach the Right Modes?

In linear control, the **controllability Gramian** $\mathcal{W}_c = \sum_{k=0}^{T-1} A^k B B^\top (A^\top)^k$ measures how easily $u$ moves each internal mode.

- **Why `target_node_count` matters:** You inject `u` at 10 evenly spaced cells (`N_step = num_cells // target_node_count`). In an ordered chain, symmetry can make certain antisymmetric or high-wavenumber modes **uncontrollable** from symmetric drive locations.
    
- **How Anderson localization enters:** In Pierre’s strong-localization regime (large disorder relative to coupling), off-diagonal coupling in $A$ shrinks, so $\mathcal{W}_c$ becomes **ill-conditioned**—cells near `target_nodes` get strongly driven while intermediate cells are nearly unreachable. That explains the "double-edged sword": a few cells may have huge, rich excursions, but the _global_ controllable subspace collapses.
    

### 2. Observability: Can `RidgeCV` See the State Needed for Prediction?

In linear control, the **observability Gramian** $\mathcal{W}_o = \sum_{k=0}^{T-1} (A^\top)^k C^\top C A^k$ measures how strongly internal states show up in your recorded sensors `Xd`.

- **What `RidgeCV` actually tests:** `RidgeCV` is a regularized **linear observer + predictor**. Even if the lattice is _controllable_, poor observability (wrong `rec_nodes`, or sensors sitting at nodal lines of key modes) means `X_train` lacks the components needed to separate past inputs.
    
- **Duality with localization:** Strong localization can _help_ observability locally (each sensor sees its own neighborhood without cross-talk), **unless** your target task requires cross-cell phase differences or multi-step memory—in which case a localized $\mathcal{W}_o$ leaves blind spots between sensors.
    

### 3. Bridging from Linear Control Theory to Nonlinear Springs

Linear Gramians only tell you about small-amplitude transport around one equilibrium. To connect them to your von Mises springs and Seara’s symmetry-breaking picture:

1. **State-dependent (LPV) linearization:** At each time step (or per equilibrium basin), the tangent stiffness matrix is $K(x_t) = \nabla^2 V(x_t)$. In a mirror-symmetric chain at rest, $K$ is even in $x$, so first-order perturbations cannot generate quadratic output terms. With rest-length disorder, prestress, or snap-through offsets, the operating point shifts so the local Jacobian/Hessian couples **even and odd** coordinates.
    
2. **Nonlinear controllability (Lie brackets / mixing):** Even if a linearized $(A, B)$ misses a mode, nonlinear coupling can _create_ reachable directions—for example, quadratic terms mixing $u_t$ with past $x_t$ (the cross-time products noted in the Seara white paper).
    
3. **Empirical Gramians & Koopman/Hankel view:** Instead of assuming a single global $A$, compute **empirical controllability/observability Gramians** from finite impulses around your actual `init_pos` (ordered vs. disordered). Comparing the **singular value decay** of the empirical Gramians against the **singular values of `X_train`** tells you whether `RidgeCV` is bottlenecked by:
    
    - _Input reachability_ (controllability),
        
    - _Sensor coverage_ (observability), or
        
    - _Nonlinear feature richness_ (high `RidgeCV` capacity on parity/chaotic tasks despite similar linear Gramians).
        

### 4. One Practical Diagnostic to Add to Your Script

Before changing the physics model, compute three numbers for both **ordered** and **disordered** runs (ideally on a predictability task like chaotic next-step or parity reconstruction, not pure i.i.d. noise):

- **Effective rank / condition number** of `X_train` (proxy for observed subspace diversity).
    
- **Impulse-response Hankel singular values** (how many past-to-future input/output modes actually survive damping + localization).
    
- **Sensitivity to `rec_nodes` subsampling** (drop half the recorded cells and refit `RidgeCV`): if $R^2$ barely moves, your chain is **over-localized / redundant**; if it craters, observability is the bottleneck.