function out = lyap_lmi(Ph, Sh, G, Ck, ck, M, mval, mlo, mhi, opt)
% lyap_lmi - quadratic Lyapunov function of the closed loop over one rate period
% (ha_extract.lyapunov).
%
%   delta_{j+1} = Phi_j delta_j + w_j   (call j = hold + controller call; L calls per period;
%                                        w_j: the nonlinear remainder of call j)
%   Psi_j = Phi_{j-1} ... Phi_0   (Psi_0 = I),  Phi = Psi_L  (the period map)
%   E = {delta : delta' inv(Q) delta <= 1} at phase 0
%
% Constraints, in coordinates scaled by the box's linear response over opt.periods periods:
%   invariance   without opt.W:  Phi Q Phi' <= lambda Q
%                with opt.W (componentwise bound of the period's accumulated remainder):
%                Q >= Phi Q Phi' / lambda + W_Q / (1 - lambda),  W_Q = nnz(W) diag(W.^2)
%                (Phi E plus the remainder box stays inside E)
%   box          the columns of G span a box inside E:  [D G'; G Q] >= 0, trace(D) <= 1
%   limits       every site check stays on its nominal side and every motor command in
%                [mlo, mhi] over Psi_j E, with its margin reduced by the remainder's effect
%                (opt.ckx{j}, opt.mx(:, j)):  r Q r' <= (margin - extra)^2
% Objective: the smallest ellipsoids over the period: sum_j trace of Psi_j E in scaled coordinates.
%
% opt.form = 'P' (with opt.W): the S-procedure in P = inv(Q) instead, one multiplier per
% remainder component:  [Phi'P Phi - mu P, Phi'P; P Phi, P - diag(tau)] <= 0,
% mu + sum(tau .* W.^2) <= 1  (states in E and remainders in the box W go to E);
% box: G'PG <= D, trace(D) <= 1; limits: [margin^2, a'; a, P] >= 0. mu = opt.lambda.
% Objective: as above, through Z >= inv(P).
%
% Ph, Sh: n x n x L; G: n x g; Ck{j}: rows a (k x n), ck{j}: values (k x 1, < 0);
% M: 4 x n motor rows, mval(:, j): motor commands on the orbit at phase j.
% opt: lambda, periods, and optionally W (n x 1), ckx (cell of k x 1), mx (4 x L).
n = size(Ph, 1); L = size(Ph, 3);
if ~isfield(opt, 'W'), opt.W = []; end
if ~isfield(opt, 'ckx'), opt.ckx = cellfun(@(c) zeros(size(c)), ck, 'UniformOutput', false); end
if ~isfield(opt, 'mx'), opt.mx = zeros(size(mval)); end
lambda = opt.lambda;
Psi = zeros(n, n, L + 1); Psi(:, :, 1) = eye(n);
for j = 1:L, Psi(:, :, j + 1) = Ph(:, :, j) * Psi(:, :, j); end
Phi = Psi(:, :, L + 1);

% scaling: largest deviation of each state in the box's linear response
Z = G; s = sum(abs(Z), 2);
for k = 1:opt.periods * L
    Z = Ph(:, :, mod(k - 1, L) + 1) * Z;
    s = max(s, sum(abs(Z), 2));
end
s(s < 1e-6 * max(s)) = 1e-6 * max(s);       % states the box does not excite: kept thin
Sd = diag(s); iS = diag(1 ./ s);

if ~isfield(opt, 'form'), opt.form = 'Q'; end
if strcmp(opt.form, 'P')
    out = aux_pform(Ph, Sh, G, Ck, ck, M, mval, mlo, mhi, opt, Psi, Phi, s, Sd, iS);
    return
end
Q = sdpvar(n, n);
Pt = iS * Phi * Sd;
F = Q >= 1e-9 * eye(n);
if isempty(opt.W)
    F = [F, [lambda * Q, Pt * Q; Q * Pt', Q] >= 0];
else
    Wt = opt.W(:) ./ s;
    WQ = nnz(Wt) * diag(Wt .^ 2);
    F = [F, [Q - WQ / (1 - lambda), Pt * Q; Q * Pt', lambda * Q] >= 0];
end
% every limit as rhat Q rhat' <= 1 (row divided by its reduced margin; ~0 rows hold anyway)
Rall = zeros(0, n); out.infeasible_limits = 0;
for j = 1:L
    if ~isempty(Ck{j})
        R = Ck{j} * Sh(:, :, j) * Psi(:, :, j) * Sd;
        mg = -ck{j} - opt.ckx{j};
        out.infeasible_limits = out.infeasible_limits + sum(mg <= 0);
        Rall = [Rall; R ./ max(mg, 1e-300)];
    end
    Mt = M * Psi(:, :, j) * Sd;
    mm = min(mval(:, j) - mlo, mhi - mval(:, j)) - opt.mx(:, j);
    out.infeasible_limits = out.infeasible_limits + sum(mm <= 0);
    Rall = [Rall; Mt ./ max(mm, 1e-300)];
end
Rall = Rall(sqrt(sum(Rall.^2, 2)) > 1e-9, :);
Rall = unique(round(Rall, 12), 'rows');
for r = 1:size(Rall, 1)
    F = [F, Rall(r, :) * Q * Rall(r, :)' <= 1];
end
out.nlimits = size(Rall, 1);
g = size(G, 2);
d = sdpvar(g, 1);
F = [F, [diag(d), (iS * G)'; iS * G, Q] >= 0, sum(d) <= 1, d >= 0];
obj = 0;                                    % the ellipsoid at every phase of the period
for j = 1:L
    Wj = iS * Psi(:, :, j) * Sd;
    obj = obj + trace(Wj * Q * Wj');
end
sol = optimize(F, obj, sdpsettings('solver', 'sdpt3', 'verbose', 0, 'sdpt3.maxit', 300));
out.info = sol.info; out.problem = sol.problem; out.scale = s;
Qv = Sd * value(Q) * Sd;
out.Q = Qv; out.Psi = Psi;
% what the solution achieves, unscaled (limit ratios <= 1 hold over the ellipsoid)
out.check_ratio = cell(1, L); out.motor_ratio = zeros(size(M, 1), L);
for j = 1:L
    if ~isempty(Ck{j})
        R = Ck{j} * Sh(:, :, j) * Psi(:, :, j);
        out.check_ratio{j} = (sqrt(max(diag(R * Qv * R'), 0)) + opt.ckx{j}) ./ (-ck{j});
    end
    for r = 1:size(M, 1)
        v = M(r, :) * Psi(:, :, j);
        out.motor_ratio(r, j) = (sqrt(max(v * Qv * v', 0)) + opt.mx(r, j)) / min(mval(r, j) - mlo, mhi - mval(r, j));
    end
end
out.decay = max(real(eig(Qv \ (Phi * Qv * Phi'))));
Qs = value(Q);
out.box = min(eig(value(diag(d)) - (iS * G)' * (Qs \ (iS * G))));   % >= -tol: box inside E
if ~isempty(opt.W)                                                     % invariance residual
    out.inv = min(eig([Qs - WQ / (1 - lambda), Pt * Qs; Qs * Pt', lambda * Qs]));
end
end


function out = aux_pform(Ph, Sh, G, Ck, ck, M, mval, mlo, mhi, opt, Psi, Phi, s, Sd, iS)
n = size(Ph, 1); L = size(Ph, 3);
P = sdpvar(n, n);
Pt = iS * Phi * Sd;
Wt = opt.W(:) ./ s;
k = find(Wt > 0);                         % remainder components
tau = sdpvar(numel(k), 1);
B = zeros(n, numel(k)); B(sub2ind([n, numel(k)], k(:)', 1:numel(k))) = 1;
mu = opt.lambda;
F = [P >= 1e-9 * eye(n), tau >= 0, ...
     [Pt' * P * Pt - mu * P, Pt' * P * B; B' * P * Pt, B' * P * B - diag(tau)] <= 0, ...
     mu + sum(tau .* Wt(k) .^ 2) <= 1];
out.infeasible_limits = 0; rows = zeros(0, n);
for j = 1:L
    if ~isempty(Ck{j})
        R = Ck{j} * Sh(:, :, j) * Psi(:, :, j) * Sd;
        mg = -ck{j} - opt.ckx{j};
        out.infeasible_limits = out.infeasible_limits + sum(mg <= 0);
        rows = [rows; R ./ max(mg, 1e-300)];
    end
    Mt = M * Psi(:, :, j) * Sd;
    mm = min(mval(:, j) - mlo, mhi - mval(:, j)) - opt.mx(:, j);
    out.infeasible_limits = out.infeasible_limits + sum(mm <= 0);
    rows = [rows; Mt ./ max(mm, 1e-300)];
end
rows = rows(sqrt(sum(rows.^2, 2)) > 1e-9, :);
rows = unique(round(rows, 12), 'rows');
for r = 1:size(rows, 1)
    F = [F, [1, rows(r, :); rows(r, :)', P] >= 0];
end
out.nlimits = size(rows, 1);
g = size(G, 2); d = sdpvar(g, 1); Gt = iS * G;
F = [F, Gt' * P * Gt <= diag(d), sum(d) <= 1, d >= 0];
Z = sdpvar(n, n);                           % Z >= inv(P): the ellipsoid's shape matrix
F = [F, [Z, eye(n); eye(n), P] >= 0];
obj = 0;
for j = 1:L
    Wj = iS * Psi(:, :, j) * Sd;
    obj = obj + trace(Wj * Z * Wj');
end
sol = optimize(F, obj, sdpsettings('solver', 'sdpt3', 'verbose', 0, 'sdpt3.maxit', 300));
out.info = sol.info; out.problem = sol.problem; out.scale = s;
Pv = value(P);
Qv = Sd * (Pv \ eye(n)) * Sd;
out.Q = Qv; out.Psi = Psi;
out.check_ratio = cell(1, L); out.motor_ratio = zeros(size(M, 1), L);
for j = 1:L
    if ~isempty(Ck{j})
        R = Ck{j} * Sh(:, :, j) * Psi(:, :, j);
        out.check_ratio{j} = (sqrt(max(diag(R * Qv * R'), 0)) + opt.ckx{j}) ./ (-ck{j});
    end
    for r = 1:size(M, 1)
        v = M(r, :) * Psi(:, :, j);
        out.motor_ratio(r, j) = (sqrt(max(v * Qv * v', 0)) + opt.mx(r, j)) / min(mval(r, j) - mlo, mhi - mval(r, j));
    end
end
out.decay = max(real(eig(Qv \ (Phi * Qv * Phi'))));
out.box = min(eig(value(diag(d)) - Gt' * Pv * Gt));
out.inv = -max(eig(value([Pt' * P * Pt - mu * P, Pt' * P * B; B' * P * Pt, B' * P * B - diag(tau)])));
out.slack = 1 - mu - sum(value(tau) .* Wt(k) .^ 2);
end
