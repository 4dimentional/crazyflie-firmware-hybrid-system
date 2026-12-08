function report = analyze_position_hybrid(R,d,directory)
% Summarize full-state generic hybrid reach output, including incomplete runs.
% Checks use whole time-interval sets intersecting the call clock, so a failed
% check is a failure to establish containment, not a trajectory counterexample.
n = numel(d.centre0); count = numel(R); scale = d.scale(:);
entry_time = nan(1,count); locations = zeros(1,count);
call_time = nan(1,count);
entry_lo = nan(n,count); entry_hi = entry_lo;
site_residual = nan(1,count); region_count = nan(1,count);
motor_lo = nan(4,count); motor_hi = motor_lo;
selected = zeros(1,count); checked_sites = 0;
clock_scale = scale(d.clock_index); tolerance = 1e-7;
for v = 1:count
    locations(v) = R(v).loc;
    if isempty(R(v).timePoint.set), continue; end
    Z = R(v).timePoint.set{1}; t = R(v).timePoint.time{1};
    if isa(t,'interval'), t = infimum(t); end
    entry_time(v) = t;
    c0 = center(Z); call_time(v) = t+0.001-c0(d.clock_index)*clock_scale;
    I = interval(Z); entry_lo(:,v) = scale.*infimum(I); entry_hi(:,v) = scale.*supremum(I);
    [motor_lo(:,v),motor_hi(:,v)] = affineBounds(Z,d.motor,scale);
    hasChild = any(arrayfun(@(rr) rr.parent==v,R));
    if ~hasChild, continue; end
    sets = R(v).timeInterval.set;
    callSets = {};
    for k = 1:numel(sets)
        C = interval(project(sets{k},d.clock_index));
        if infimum(C)*clock_scale<=0.001+1e-10 && supremum(C)*clock_scale>=0.001-1e-10
            callSets{end+1} = sets{k}; %#ok<AGROW>
        end
    end
    if isempty(callSets), continue; end
    candidates = find(d.sources==locations(v)); inside = [];
    for tr = candidates
        H = d.guards{tr}; sup = -inf(size(H,1),1);
        for k = 1:numel(callSets)
            [~,upper] = affineBounds(callSets{k},H,scale); sup = max(sup,upper);
        end
        if all(sup<=tolerance), inside(end+1) = tr; end %#ok<AGROW>
    end
    region_count(v) = numel(inside);
    if numel(inside)~=1, continue; end
    tr = inside(1); selected(v) = tr; H = d.sites{tr};
    sup = -inf(size(H,1),1);
    for k = 1:numel(callSets)
        [~,upper] = affineBounds(callSets{k},H,scale); sup = max(sup,upper);
    end
    checked_sites = checked_sites+numel(sup);
    if isempty(sup), site_residual(v) = -inf; else, site_residual(v) = max(sup); end
end
valid = find(isfinite(entry_time)); last = valid(end);
motorOff = abs(motor_lo)<1e-7 & abs(motor_hi)<1e-7;
motorBad = ~motorOff & (motor_lo<d.motor_lo-tolerance | motor_hi>d.motor_hi+tolerance);
regionBad = find(isfinite(region_count) & region_count~=1,1);
siteBad = find(site_residual>tolerance,1);
motorBadVisit = find(any(motorBad,1),1);
report = struct('visits',count,'last_entry_time_s',entry_time(last), ...
    'checked_nominal_site_constraints',checked_sites, ...
    'first_region_check_inconclusive_time_s',timeOrEmpty(regionBad,entry_time), ...
    'first_nominal_site_check_inconclusive_time_s',timeOrEmpty(siteBad,entry_time), ...
    'first_nominal_site_check_inconclusive_call_time_s',timeOrEmpty(siteBad,call_time), ...
    'first_actuator_check_inconclusive_time_s',timeOrEmpty(motorBadVisit,entry_time), ...
    'last_entry_position_radius_m',((entry_hi(d.position_indices,last)-entry_lo(d.position_indices,last))/2)', ...
    'last_entry_pitch_interval_rad',[entry_lo(97,last),entry_hi(97,last)], ...
    'check_times_are_visit_entry_times',true, ...
    'checks_scope','Whole call-intersecting time-interval sets; entry-set actuator bounds; failed containment is inconclusive');
save(fullfile(directory,'analysis.mat'),'entry_time','call_time','locations','entry_lo','entry_hi', ...
    'site_residual','region_count','motor_lo','motor_hi','selected','-v7');
fid=fopen(fullfile(directory,'analysis.json'),'w'); fprintf(fid,'%s\n',jsonencode(report,PrettyPrint=true)); fclose(fid);
end

function [lower,upper] = affineBounds(Z,H,scale)
if isempty(H), lower=zeros(0,1); upper=lower; return; end
M = H(:,1:end-1).*scale'; b = H(:,end);
if isa(Z,'zonotope')
    c = M*center(Z)+b; r = sum(abs(M*generators(Z)),2);
    lower = c-r; upper = c+r;
else
    lower=zeros(size(M,1),1); upper=lower;
    for j=1:size(M,1)
        lower(j)=supportFunc(Z,M(j,:)','lower')+b(j);
        upper(j)=supportFunc(Z,M(j,:)','upper')+b(j);
    end
end
end

function t = timeOrEmpty(index,times)
if isempty(index), t=[]; else, t=times(index); end
end
