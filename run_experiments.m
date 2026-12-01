% RUN_EXPERIMENTS  Runs the three parametric studies (Sections IV.A - IV.C),
% computes heat flux and edge heat flow (Trapezoidal vs. Simpson's 1/3),
% verifies energy balance, and exports IEEE-formatted figures.
%
% OUTPUTS (saved to current folder):
%   fig_IV_A_baseline.png
%   fig_IV_B_hotspot_vs_uniform.png
%   fig_IV_C_copper_vs_aluminum.png

clear; clc; close all;

% Shared setup (per HANDOFF.md)
P = parameters();
P.Lx = 0.02;  P.Ly = 0.02;        % plate size [m]
P.Nx = 41;    P.Ny = 41;          % grid nodes (40 intervals, even for Simpson)
P.t  = 0.0025;                    % plate thickness [m]
P.h  = 1000;                      % top-face convection [W/(m^2*K)]
Ptot = 10.0;                      % total heat source power [W]

grid = build_grid(P);
rad_edge   = struct('type', 'radiative');
bc_all_rad = struct('S', rad_edge, 'N', rad_edge, 'W', rad_edge, 'E', rad_edge);

% --- IV.A: Baseline case (South = Thot, N/W/E = radiating) ---
P_base   = P;
P_base.k = material_k('copper', 325);
P_base.q = make_source(grid, 'rect', Ptot, P.t, P.Lx/2, P.Ly/2, 0.002);

[A_b, b_b, nodes_b] = assemble_system(P_base, grid);
T_base = reshape(solve_nonlinear_gs(A_b, b_b, nodes_b, P_base), grid.Nx, grid.Ny).';

figure('Name', 'IV.A Baseline');
plot_thermal_map(T_base, grid, P_base, gca, ...
    sprintf('Baseline: Copper, 4 mm Hotspot (Peak = %.2f K)', max(T_base(:))), []);
fig_style(3.5, 2.8);
saveas(gcf, 'fig_IV_A_baseline.png');

print_energy_balance('IV.A Baseline', T_base, grid, P_base, nodes_b, ...
    {'S', 'N', 'W', 'E'}, {'gradient', 'radiation', 'radiation', 'radiation'});

% --- IV.B: Hotspot vs. uniform source (10 W, all edges radiating) ---
P_hot    = P;
P_hot.bc = bc_all_rad;
P_hot.k  = material_k('copper', 325);
P_hot.q  = make_source(grid, 'rect', Ptot, P.t, P.Lx/2, P.Ly/2, 0.002);
[A_h, b_h, nodes_h] = assemble_system(P_hot, grid);
T_hot = reshape(solve_nonlinear_gs(A_h, b_h, nodes_h, P_hot), grid.Nx, grid.Ny).';

P_uni    = P;
P_uni.bc = bc_all_rad;
P_uni.k  = material_k('copper', 325);
P_uni.q  = make_source(grid, 'uniform', Ptot, P.t);
[A_u, b_u, nodes_u] = assemble_system(P_uni, grid);
T_uni = reshape(solve_nonlinear_gs(A_u, b_u, nodes_u, P_uni), grid.Nx, grid.Ny).';

clim_B = [min([T_hot(:); T_uni(:)]), max([T_hot(:); T_uni(:)])];
figure('Name', 'IV.B Hotspot vs Uniform');
fig_style(7.16, 2.8);             % full IEEE two-column width

axB1 = subplot(1, 2, 1);
plot_thermal_map(T_hot, grid, P_hot, axB1, ...
    sprintf('Hotspot (Peak %.2f K, \\DeltaT = %.2f K)', max(T_hot(:)), max(T_hot(:)) - min(T_hot(:))), clim_B);

axB2 = subplot(1, 2, 2);
plot_thermal_map(T_uni, grid, P_uni, axB2, ...
    sprintf('Uniform (Peak %.2f K, \\DeltaT = %.2f K)', max(T_uni(:)), max(T_uni(:)) - min(T_uni(:))), clim_B);
saveas(gcf, 'fig_IV_B_hotspot_vs_uniform.png');

rad_modes = {'radiation', 'radiation', 'radiation', 'radiation'};
print_energy_balance('IV.B Hotspot', T_hot, grid, P_hot, nodes_h, {'S', 'N', 'W', 'E'}, rad_modes);
print_energy_balance('IV.B Uniform', T_uni, grid, P_uni, nodes_u, {'S', 'N', 'W', 'E'}, rad_modes);

% --- IV.C: Copper vs. aluminum (10 W hotspot, all edges radiating) ---
P_cu = P_hot;  T_cu = T_hot;      % reuse copper hotspot solution

P_al   = P_hot;
P_al.k = material_k('aluminum', 325);
[A_al, b_al, nodes_al] = assemble_system(P_al, grid);
T_al = reshape(solve_nonlinear_gs(A_al, b_al, nodes_al, P_al), grid.Nx, grid.Ny).';

clim_C = [min([T_cu(:); T_al(:)]), max([T_cu(:); T_al(:)])];
figure('Name', 'IV.C Copper vs Aluminum');
fig_style(7.16, 2.8);

axC1 = subplot(1, 2, 1);
plot_thermal_map(T_cu, grid, P_cu, axC1, ...
    sprintf('Copper (k = %.1f, Peak %.2f K)', P_cu.k, max(T_cu(:))), clim_C);

axC2 = subplot(1, 2, 2);
plot_thermal_map(T_al, grid, P_al, axC2, ...
    sprintf('Aluminum (k = %.1f, Peak %.2f K)', P_al.k, max(T_al(:))), clim_C);
saveas(gcf, 'fig_IV_C_copper_vs_aluminum.png');

print_energy_balance('IV.C Aluminum', T_al, grid, P_al, nodes_al, {'S', 'N', 'W', 'E'}, rad_modes);


function [qx, qy] = plot_thermal_map(T, grid, P, ax, title_str, clim_range)
% PLOT_THERMAL_MAP  Compute heat flux q = -k*grad(T) and plot contour + quiver.
% INPUT : T           temperature map [Ny x Nx] in K
%         grid        struct from build_grid
%         P           parameters struct (uses P.k)
%         ax          target axes handle
%         title_str   subplot title
%         clim_range  [cmin cmax] shared color scale, or [] for auto
% OUTPUT: qx, qy      heat flux components [W/m^2]

    [dTdx, dTdy] = gradient(T, grid.dx, grid.dy);
    qx = -P.k * dTdx;
    qy = -P.k * dTdy;

    axes(ax);
    contourf(ax, grid.X*1e3, grid.Y*1e3, T, 20, 'LineColor', 'none');
    colormap(ax, parula);
    cb = colorbar(ax);
    cb.Label.String = 'T [K]';
    if ~isempty(clim_range)
        clim(ax, clim_range);
    end
    hold(ax, 'on');

    skip = max(1, round(grid.Nx / 12));                   % subsample quiver arrows
    quiver(ax, grid.X(1:skip:end, 1:skip:end)*1e3, ...
               grid.Y(1:skip:end, 1:skip:end)*1e3, ...
               qx(1:skip:end, 1:skip:end), ...
               qy(1:skip:end, 1:skip:end), ...
               0.6, 'k', 'LineWidth', 0.8);

    axis(ax, 'equal', 'tight');
    xlabel(ax, 'x [mm]');  ylabel(ax, 'y [mm]');
    title(ax, title_str, 'FontWeight', 'normal');
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 9, 'Box', 'on');
    hold(ax, 'off');
end

function T = solve_nonlinear_gs(A, b, nodes, P)
% SOLVE_NONLINEAR_GS  Fast fixed-point solver for A*T - b + rho*(T^4 - Tamb^4) = 0.

T = P.Tamb * ones(length(b), 1);
for iter = 1:200
    Told = T;
    rhs  = b - nodes.rho .* (T.^4 - P.Tamb^4);
    T    = A \ rhs;
    if norm(T - Told, inf) < P.tol
        break;
    end
end
end

function print_energy_balance(label, T, grid, P, nodes, edges, modes)
% PRINT_ENERGY_BALANCE  Compare Trapezoidal vs. Simpson edge heat flows and
% audit total heat in (nodes.Psrc*t) against heat out (edges + top convection).

    fprintf('\n[%s] Min T = %.2f K | Max T = %.2f K | Spread = %.2f K\n', ...
            label, min(T(:)), max(T(:)), max(T(:)) - min(T(:)));
    fprintf('  Edge | Mode      | Trap [W]   | Simpson [W]\n');
    fprintf('  -----+-----------+------------+------------\n');

    Q_edges_trap = 0;  Q_edges_simp = 0;
    for i = 1:numel(edges)
        Qt = heat_flow(T, grid, P, 'trap',    edges{i}, modes{i}) * P.t;
        Qs = heat_flow(T, grid, P, 'simpson', edges{i}, modes{i}) * P.t;
        fprintf('  %-4s | %-9s | %10.5f | %10.5f\n', edges{i}, modes{i}, Qt, Qs);
        Q_edges_trap = Q_edges_trap + Qt;
        Q_edges_simp = Q_edges_simp + Qs;
    end

    wxv = grid.dx * ones(1, grid.Nx);  wxv([1 end]) = grid.dx/2;   % trapezoid weights
    wyv = grid.dy * ones(1, grid.Ny);  wyv([1 end]) = grid.dy/2;
    Q_conv = sum(sum(P.h * (T - P.Tamb) .* (wyv.' * wxv)));

    Q_in  = nodes.Psrc * P.t;
    Q_out = Q_edges_trap + Q_conv;
    fprintf('  -> Edge total  : Trap = %.5f W | Simpson = %.5f W\n', Q_edges_trap, Q_edges_simp);
    fprintf('  -> Top conv.   : %.5f W\n', Q_conv);
    fprintf('  -> Energy check: In = %.5f W | Out = %.5f W | Diff = %.2e W\n', ...
            Q_in, Q_out, abs(Q_in - Q_out));
end