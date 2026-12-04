function u = cf_plant_inputs(regs, cfg)
% cf_plant_inputs - findeoms inputs (body torques, thrust) from the controller outputs
% regs = (thrust, roll, pitch, yaw).
% cfg.linear false: the firmware actuator chain (cf_legacy_actuator) and the wrench map;
% cfg.linear true:  the linear map G of plant.linear_actuator (the reach model's actuator).
if cfg.linear
    u = cfg.G * regs(:);
else
    f = cf_legacy_actuator(regs(1), regs(2), regs(3), regs(4), cfg.K, cfg.cast);
    u = cfg.win(cfg.W * f);
end
end
