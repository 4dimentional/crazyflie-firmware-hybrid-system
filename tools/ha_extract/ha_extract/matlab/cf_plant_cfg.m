function out = cf_plant_cfg(in)
% cf_plant_cfg - the plant parameters the closed-loop flow functions read (set from Python by
% closed_loop.PlantSession; one plant per MATLAB session).
persistent cfg
if nargin > 0
    cfg = in;
end
out = cfg;
end
