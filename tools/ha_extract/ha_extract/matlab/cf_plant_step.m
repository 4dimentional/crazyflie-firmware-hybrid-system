function xp = cf_plant_step(xp, regs, dt, cfg)
% cf_plant_step - the plant over dt with the controller outputs regs held (the C reference loop).
% cfg: K (actuator constants), W (wrench from motor forces), cast, rhs (findeoms h(xp, u)),
% win (findeoms inputs from the wrench), RelTol, AbsTol.
f = cf_legacy_actuator(regs(1), regs(2), regs(3), regs(4), cfg.K, cfg.cast);
u = cfg.win(cfg.W * f);
opts = odeset('RelTol', cfg.RelTol, 'AbsTol', cfg.AbsTol);
[~, X] = ode45(@(t, x) cfg.rhs(x, u), [0 dt], xp(:), opts);
xp = X(end, :)';
end
