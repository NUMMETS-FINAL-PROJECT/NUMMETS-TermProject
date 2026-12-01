%% RUN_PAPER_METRICS
% Combined script computing metrics for:
%   - Section III-B: Analytical Laplace L_inf error (41x41)
%   - Section III-C (Table II): Grid refinement (21x21, 41x41, 81x81)
%   - Section IV-E (Table III): Jacobi, GS, SOR omega sweep, timing, energy balance

clear; clc;

%% 1. ANALYTICAL LAPLACE CHECK (Section III-B)
P_lap = parameters();
P_lap.Lx = 0.02;  P_lap.Ly = 0.02;
P_lap.Nx = 41;    P_lap.Ny = 41;
P_lap.t  = 0.0025;
P_lap.h  = 0;
P_lap.q  = zeros(P_lap.Ny, P_lap.Nx);
P_lap.Tamb = 0;
P_lap.k  = 400;

grid_lap = build_grid(P_lap);
[A_l, b_l, ~] = assemble_system(P_lap, grid_lap);

% Enforce pure Dirichlet boundaries directly in A_l and b_l:
% T = 0 on South (j=1), West (i=1), East (i=Nx); T = T0*sin(pi*x/Lx) on North (j=Ny)
T0 = 100.0;
Nx = grid_lap.Nx; Ny = grid_lap.Ny;
for j = 1:Ny
    for i = 1:Nx
        idx = (j - 1) * Nx + i;
        if j == 1 || i == 1 || i == Nx
            A_l(idx, :) = 0;  A_l(idx, idx) = 1;  b_l(idx) = 0;
        elseif j == Ny
            A_l(idx, :) = 0;  A_l(idx, idx) = 1;
            b_l(idx) = T0 * sin(pi * grid_lap.X(j, i) / P_lap.Lx);
        end
    end
end

T_num_lap   = reshape(A_l \ b_l, Nx, Ny).';
T_exact_lap = T0 * (sinh(pi * grid_lap.Y / P_lap.Ly) / sinh(pi)) .* sin(pi * grid_lap.X / P_lap.Lx);
E_Linf_laplace = max(abs(T_num_lap(:) - T_exact_lap(:)));

fprintf('=== SECTION III-B: ANALYTICAL LAPLACE (41x41) ===\n');
fprintf('Stopping tolerance tol = %.1e\n', P_lap.tol);
fprintf('L_inf error vs exact   = %.4e K\n\n', E_Linf_laplace);

%% 2. GRID REFINEMENT STUDY (Section III-C / Table II)
N_list = [21, 41, 81];
xs = 0.0125; % off-node sensor x [m] (adjust if specified by group)
ys = 0.0125; % off-node sensor y [m]

P_base_cfg = parameters();
P_base_cfg.Lx = 0.02;  P_base_cfg.Ly = 0.02;
P_base_cfg.t  = 0.0025;
P_base_cfg.h  = 1000;
P_base_cfg.tol = 1e-8;
Ptot = 10.0;

results_grid = struct();
for idx = 1:numel(N_list)
    N = N_list(idx);
    Pg = P_base_cfg;
    Pg.Nx = N;  Pg.Ny = N;
    g = build_grid(Pg);
    Pg.k = material_k('copper', 325);
    Pg.q = make_source(g, 'rect', Ptot, Pg.t, Pg.Lx/2, Pg.Ly/2, 0.002);

    [Ag, bg, nodesg] = assemble_system(Pg, g);
    Tg = reshape(solve_fixed_point(Ag, bg, nodesg, Pg, 500), g.Nx, g.Ny).';

    [Q_ed_simp, Q_ed_trap, Q_conv] = compute_all_heat_flows(Tg, g, Pg);

    results_grid(idx).N = N;
    results_grid(idx).dx_mm = g.dx * 1e3;
    results_grid(idx).T = Tg;
    results_grid(idx).T_max = max(Tg(:));
    results_grid(idx).T_sensor = cubic_lagrange_2d(g.x, g.y, Tg, xs, ys);
    results_grid(idx).Q_edges_simp = Q_ed_simp;
    results_grid(idx).Q_edges_trap = Q_ed_trap;
    results_grid(idx).Q_tot_simp = Q_ed_simp + Q_conv;
end

T_81 = results_grid(3).T;
T_ref_21 = T_81(1:4:end, 1:4:end);
T_ref_41 = T_81(1:2:end, 1:2:end);

E_L2_21 = sqrt(mean((results_grid(1).T(:) - T_ref_21(:)).^2));
E_L2_41 = sqrt(mean((results_grid(2).T(:) - T_ref_41(:)).^2));
p_41    = log(E_L2_21 / E_L2_41) / log(2);

fprintf('=== SECTION III-C / TABLE II: GRID REFINEMENT ===\n');
fprintf('Grid   | dx [mm] | T_max [K] | T_sens [K] | Q_ed_Simp [W] | Q_tot_Simp [W] | E_L2 vs 81 [K] | Order p\n');
fprintf('-------+---------+-----------+------------+---------------+----------------+----------------+--------\n');
fprintf('21x21  | %7.4f | %9.4f | %10.4f | %13.5f | %14.5f | %14.4e |    ---\n', ...
    results_grid(1).dx_mm, results_grid(1).T_max, results_grid(1).T_sensor, ...
    results_grid(1).Q_edges_simp, results_grid(1).Q_tot_simp, E_L2_21);
fprintf('41x41  | %7.4f | %9.4f | %10.4f | %13.5f | %14.5f | %14.4e | %7.3f\n', ...
    results_grid(2).dx_mm, results_grid(2).T_max, results_grid(2).T_sensor, ...
    results_grid(2).Q_edges_simp, results_grid(2).Q_tot_simp, E_L2_41, p_41);
fprintf('81x81  | %7.4f | %9.4f | %10.4f | %13.5f | %14.5f |            --- |    ---\n', ...
    results_grid(3).dx_mm, results_grid(3).T_max, results_grid(3).T_sensor, ...
    results_grid(3).Q_edges_simp, results_grid(3).Q_tot_simp);

fprintf('Shift T_max (41 vs 81)    = %.4f K\n', abs(results_grid(2).T_max - results_grid(3).T_max));
fprintf('Shift T_sensor (41 vs 81) = %.4f K\n\n', abs(results_grid(2).T_sensor - results_grid(3).T_sensor));

%% 3. EFFICIENCY STUDY (Section IV-E / Table III)
omegas = 1.00 : 0.02 : 1.98;
w_th_41 = 2 / (1 + sin(pi / (41 - 1)));
fprintf('=== SECTION IV-E: OMEGA SWEEP & EFFICIENCY ===\n');
fprintf('Theoretical optimal omega (41x41 Dirichlet): %.4f\n', w_th_41);

best_w = zeros(size(N_list));
for idx = 1:numel(N_list)
    N = N_list(idx);
    Pe = P_base_cfg; Pe.Nx = N; Pe.Ny = N; Pe.tol = 1e-6;
    ge = build_grid(Pe);
    Pe.k = material_k('copper', 325);
    Pe.q = make_source(ge, 'rect', Ptot, Pe.t, Pe.Lx/2, Pe.Ly/2, 0.002);
    [Ae, be, nodese] = assemble_system(Pe, ge);

    iters_w = inf(size(omegas));
    div_w = NaN;
    for k_idx = 1:numel(omegas)
        w = omegas(k_idx);
        [~, it, ok] = fast_sor_nl(Ae, be, nodese, Pe, w, 12000);
        if ok
            iters_w(k_idx) = it;
        elseif isnan(div_w)
            div_w = w;
        end
    end
    [min_it, b_idx] = min(iters_w);
    best_w(idx) = omegas(b_idx);
    fprintf('Grid %dx%d: w_opt = %.2f (iters = %d), diverged/stalled at w = %.2f\n', ...
        N, N, best_w(idx), min_it, div_w);
end

fprintf('\nCase | Grid  | Solver/w   | Avg Iters | Avg Time [s] | Energy Res [%%]\n');
fprintf('-----+-------+------------+-----------+--------------+----------------\n');

Plin = P_base_cfg; Plin.Nx = 41; Plin.Ny = 41; Plin.tol = 1e-6;
glin = build_grid(Plin);
Plin.k = material_k('copper', 325);
Plin.q = make_source(glin, 'rect', Ptot, Plin.t, Plin.Lx/2, Plin.Ly/2, 0.002);
[Alin, blin, nodeslin] = assemble_system(Plin, glin);
nodeslin.rho = zeros(size(blin));

modes_lin = {'jacobi', 'gs', 'sor'};
w_lin     = [1.0, 1.0, best_w(2)];
for s = 1:3
    [it_m, t_m, res_m] = bench_fast(Alin, blin, nodeslin, Plin, glin, modes_lin{s}, w_lin(s));
    fprintf('Lin  | 41x41 | %-10s | %9.1f | %12.4f | %13.4f\n', ...
        sprintf('%s(%.2f)', modes_lin{s}, w_lin(s)), it_m, t_m, res_m);
end

for idx = 1:numel(N_list)
    N = N_list(idx);
    Pnl = P_base_cfg; Pnl.Nx = N; Pnl.Ny = N; Pnl.tol = 1e-6;
    gnl = build_grid(Pnl);
    Pnl.k = material_k('copper', 325);
    Pnl.q = make_source(gnl, 'rect', Ptot, Pnl.t, Pnl.Lx/2, Pnl.Ly/2, 0.002);
    [Anl, bnl, nodesnl] = assemble_system(Pnl, gnl);
    [it_m, t_m, res_m] = bench_fast(Anl, bnl, nodesnl, Pnl, gnl, 'sor', best_w(idx));
    fprintf('NonL | %dx%d | SOR(%.2f)  | %9.1f | %12.4f | %13.4f\n', ...
        N, N, best_w(idx), it_m, t_m, res_m);
end

%% --- LOCAL HELPER FUNCTIONS ---
function T = solve_fixed_point(A, b, nodes, P, max_it)
    T = P.Tamb * ones(length(b), 1);
    for it = 1:max_it
        Told = T;
        rhs  = b - nodes.rho .* (T.^4 - P.Tamb^4);
        T    = A \ rhs;
        if max(abs(T - Told)) / max(max(abs(T)), 1e-12) < P.tol
            break;
        end
    end
end

function [T, it, ok] = fast_sor_nl(A, b, nodes, P, w, max_it)
    n = length(b);
    T = P.Tamb * ones(n, 1);
    D = spdiags(diag(A), 0, n, n);
    L = tril(A, -1);
    U = triu(A, 1);
    M = D + w * L;
    N_mat = (1 - w) * D - w * U;

    ok = false;
    for it = 1:max_it
        Told = T;
        rhs_nl = b - nodes.rho .* (Told.^4 - P.Tamb^4);
        T = M \ (N_mat * Told + w * rhs_nl);
        rel_err = max(abs(T - Told) ./ max(abs(T), 1e-12));
        if any(~isfinite(T)) || rel_err > 1e6
            ok = false; return;
        end
        if rel_err < P.tol
            ok = true; return;
        end
    end
end

function [avg_it, avg_t, eps_bal_pct] = bench_fast(A, b, nodes, P, g, method, w)
    n = length(b);
    diagA = diag(A);
    R = A - spdiags(diagA, 0, n, n);
    times = zeros(1, 3); iters = zeros(1, 3);

    for r = 1:3
        tic;
        if strcmpi(method, 'jacobi')
            T = P.Tamb * ones(n, 1);
            for it = 1:15000
                Told = T;
                rhs_nl = b - nodes.rho .* (Told.^4 - P.Tamb^4);
                T = (rhs_nl - R * Told) ./ diagA;
                if max(abs(T - Told) ./ max(abs(T), 1e-12)) < P.tol, break; end
            end
        else
            [T, it, ~] = fast_sor_nl(A, b, nodes, P, w, 15000);
        end
        times(r) = toc;
        iters(r) = it;
    end
    avg_it = mean(iters);
    avg_t  = mean(times);

    T_mat = reshape(T, g.Nx, g.Ny).';
    [Q_ed, ~, Q_conv] = compute_all_heat_flows(T_mat, g, P);
    Q_out = Q_ed + Q_conv;
    Q_in  = nodes.Psrc * P.t;
    eps_bal_pct = (abs(Q_out - Q_in) / max(abs(Q_in), 1e-12)) * 100;
end

function [Q_ed_simp, Q_ed_trap, Q_conv] = compute_all_heat_flows(T, grid, P)
    edges = {'S', 'N', 'W', 'E'};
    modes = {'gradient', 'radiation', 'radiation', 'radiation'};
    Q_ed_simp = 0;
    Q_ed_trap = 0;
    for i = 1:numel(edges)
        Q_ed_simp = Q_ed_simp + heat_flow(T, grid, P, 'simpson', edges{i}, modes{i}) * P.t;
        Q_ed_trap = Q_ed_trap + heat_flow(T, grid, P, 'trap',    edges{i}, modes{i}) * P.t;
    end
    wxv = grid.dx * ones(1, grid.Nx);  wxv([1 end]) = grid.dx/2;
    wyv = grid.dy * ones(1, grid.Ny);  wyv([1 end]) = grid.dy/2;
    Q_conv = sum(sum(P.h * (T - P.Tamb) .* (wyv.' * wxv)));
end

function val = cubic_lagrange_2d(x, y, T, xs, ys)
    [~, ix] = min(abs(x - xs));
    [~, iy] = min(abs(y - ys));
    ix0 = max(1, min(numel(x) - 3, ix - 1));
    iy0 = max(1, min(numel(y) - 3, iy - 1));
    xs4 = x(ix0:ix0+3);
    ys4 = y(iy0:iy0+3);
    T4  = T(iy0:iy0+3, ix0:ix0+3);

    Lx = ones(1, 4);
    Ly = ones(1, 4);
    for a = 1:4
        for m = 1:4
            if m ~= a
                Lx(a) = Lx(a) * (xs - xs4(m)) / (xs4(a) - xs4(m));
                Ly(a) = Ly(a) * (ys - ys4(m)) / (ys4(a) - ys4(m));
            end
        end
    end
    val = Ly * T4 * Lx.';
end