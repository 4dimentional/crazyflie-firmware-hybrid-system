function result=run_hybrid_refined(dataDir,out,duration,timeStep,order,refresh,compact)
% Direct CORA hybridAutomaton/reach on the 119-state model, or its exact
% 71-state projection after eliminating unused fixed coordinates. Contained-point guard
% intersections and optional invariant re-enclosure inside transition handling.
% The branch queue, continuous propagation and controller resets remain CORA's.
if nargin<7,compact=false;end
addpath(dataDir); d=load(fullfile(dataDir,'input.mat'));
originalDimension=numel(d.centre0);full_indices=1:originalDimension;
if compact
    % Exact projection: these discarded coordinates occur in no retained
    % reset equation, guard, nominal-site condition, or actuator map. The
    % generated flow already depends only on active coordinates and clock.
    keep=[d.active(:)',d.clock_index];drop=setdiff(1:originalDimension,keep);
    for k=1:numel(d.reset_maps)
        assert(all(d.reset_maps{k}(keep,drop)==0,'all'));
        assert(all(d.guards{k}(:,drop)==0,'all') && all(d.sites{k}(:,drop)==0,'all'));
        d.reset_maps{k}=d.reset_maps{k}([keep,originalDimension+1],[keep,originalDimension+1]);
        d.guards{k}=d.guards{k}(:,[keep,originalDimension+1]);
        d.sites{k}=d.sites{k}(:,[keep,originalDimension+1]);
    end
    assert(all(d.motor(:,drop)==0,'all'));
    d.motor=d.motor(:,[keep,originalDimension+1]);
    d.position_indices=arrayfun(@(j) find(keep==j),d.position_indices);
    d.centre0=d.centre0(keep);d.generators0=d.generators0(keep,:);d.scale=d.scale(keep);
    d.active=1:(numel(keep)-1);d.clock_index=numel(keep);full_indices=keep;
end
n=numel(d.centre0); S=diag(d.scale); Si=diag(1./d.scale);
systemName='cf_direct_quadrotor_probe';
if compact,systemName='cf_direct_quadrotor_compact';end
sys=nonlinearSys(systemName, ...
    @(x,u) quadFlow(x,u,d.active,d.clock_index,d.scale),n,1);
clockRow=zeros(1,n);clockRow(d.clock_index)=d.scale(d.clock_index);
inv=polytope(clockRow,.001);
for j=1:numel(d.reset_maps)
    H=d.guards{j}; guard=polytope(H(:,1:n)*S,-H(:,end),clockRow,.001);
    A=d.reset_maps{j};
    reset=linearReset(Si*A(1:n,1:n)*S,zeros(n,1),Si*A(1:n,end));
    trs(j)=transition(guard,reset,d.targets(j)); %#ok<AGROW>
end
for j=1:max([d.sources,d.targets])
    locs(j)=location(sprintf('phase_%d',j),inv,trs(d.sources==j),sys); %#ok<AGROW>
end
HA=hybridAutomaton('cf_direct_quadrotor_refined',locs);
% A tiny endpoint padding prevents MATLAB's colon grid from losing the
% final step after accumulated roundoff in repeated HA transition times.
% Export still requires every requested point and interval through duration.
solverFinal=duration+1e-9;
params=struct('R0',zonotope(Si*d.centre0,Si*d.generators0),'U',zonotope(0), ...
    'startLoc',d.start_location,'finalLoc',0,'tFinal',solverFinal);
options=struct('alg','lin','tensorOrder',2,'timeStep',timeStep, ...
    'taylorTerms',4,'zonotopeOrder',order,'guardIntersect','zonoGirard', ...
    'enclose',{{'pca'}},'guardOrder',5,'verbose',false);
P=zeros(3,n); P(:,d.position_indices)=diag([1,-1,-1])*S(d.position_indices,d.position_indices);
options.hybridExtension=struct('containedTimePoint',true,'transitionHook',@checkAndRefine, ...
    'outputProjection',P,'reusePreparedDerivatives',true);
count=0;checked=0;identityCount=0;maxSite=-inf;maxMotorExcess=-inf;
capacity=ceil(duration/.001)+2;
call_time=nan(1,capacity); selected=zeros(1,capacity);
pre_lo=nan(n,capacity);pre_hi=pre_lo;post_lo=pre_lo;post_hi=pre_lo;
result=struct('status','running','requested_horizon_s',duration,'solver_horizon_s',solverFinal,'states',n, ...
    'original_states',originalDimension,'discarded_unused_coordinates',originalDimension-n, ...
    'retained_original_indices',full_indices, ...
    'locations',numel(locs),'transitions',numel(trs),'refresh',refresh, ...
    'stored_projection','firmware position xyz; propagation retains the full active joint state and clock');
started=tic; writeJson(fullfile(out,'hybrid.json'),result);
fprintf('Preparing direct HA: %d joint states, %d locations, %.3f s horizon.\n',n,numel(locs),duration);
try
    [R,reach_ok]=reach(HA,params,options);
    result.cora_specification_flag=reach_ok;
    result.visits=numel(R); maximumTime=0;
    for i=1:numel(R)
        for j=1:numel(R(i).timePoint.time)
            t=R(i).timePoint.time{j};if isa(t,'interval'),t=supremum(t);end
            maximumTime=max(maximumTime,t);
        end
    end
    result.maximum_time_s=maximumTime;
    result.expected_calls=floor((duration+.0005)/.001+1e-8);
    result.requested_horizon_reached=maximumTime>=duration-1e-10 && count==result.expected_calls;
    if result.requested_horizon_reached,result.status='completed';else,result.status='incomplete';end
    result.reach_seconds=toc(started);
    temp=[tempname,'.mat'];save(temp,'R','-v7.3');
    [ok,message]=movefile(temp,fullfile(out,'position_sets.mat'));assert(ok,message);
    export_hybrid_positions(R,out,duration,timeStep);
catch ME
    result.status='failed';result.requested_horizon_reached=false;
    result.identifier=ME.identifier;result.message=getReport(ME,'extended','hyperlinks','off');
    fprintf(2,'%s\n',result.message);
end
saveAudit(); result.elapsed_seconds=toc(started);
result.controller_calls=count;result.checked_constraints=checked;
result.guard_identity_count=identityCount;result.max_nominal_residual=maxSite;
result.max_motor_domain_excess=maxMotorExcess;
result.all_calls_used_contained_time_points=identityCount==count;
writeJson(fullfile(out,'hybrid.json'),result);
fprintf('Refined direct HA: %s, calls=%d, elapsed=%.3f s\n',result.status,count,result.elapsed_seconds);

    function Z=checkAndRefine(stage,Z,loc,localIndex,context)
        locationIndex=sscanf(loc.name,'phase_%d');
        candidates=find(d.sources==locationIndex);tr=candidates(localIndex);
        assert(isa(Z,'zonotope') && dim(Z)==n);
        assert(strcmp(context.setType,'time-point') && context.guardIdentity, ...
            'A transition did not preserve its contained time-point set');
        assert(rad(context.time)<1e-10,'The controller call time is uncertain');
        t=infimum(context.time);
        if strcmp(stage,'before')
            if refresh,Z=refreshFull(Z);end
            upper=upperAffine(Z,d.guards{tr});
            assert(all(upper<=1e-8),'Refined set does not remain inside its selected guard');
            upper=upperAffine(Z,d.sites{tr});
            checked=checked+numel(upper);maxSite=max([maxSite;upper]);
            assert(all(upper<=1e-7),'Controller nominal branch condition is not certified');
            I=interval(S*Z); pre_lo(:,count+1)=infimum(I);pre_hi(:,count+1)=supremum(I);
        else
            M=d.motor(:,1:n)*S; b=d.motor(:,end);
            mid=M*center(Z)+b;radius=sum(abs(M*generators(Z)),2);
            lower=mid-radius;upper=mid+radius;
            off=abs(lower)<1e-9 & abs(upper)<1e-9;
            excess=max(d.motor_lo-lower,upper-d.motor_hi);excess(off)=0;
            maxMotorExcess=max([maxMotorExcess;excess]); checked=checked+4;
            assert(all(off | (lower>=d.motor_lo & upper<=d.motor_hi)), ...
                'Actuator unsaturated domain is not certified');
            count=count+1; identityCount=identityCount+1;
            call_time(count)=t;selected(count)=tr;
            I=interval(S*Z);post_lo(:,count)=infimum(I);post_hi(:,count)=supremum(I);
            reportEvery=min(100,max(1,round(capacity/10)));
            if mod(count,reportEvery)==0 || count==1
                radius=(post_hi(d.position_indices,count)-post_lo(d.position_indices,count))/2;
                fprintf('call=%d t=%.4f elapsed=%.2f position_radius=%s generators=%d\n', ...
                    count,t,toc(started),mat2str(radius',6),size(generators(Z),2));
                progress=struct('calls',count,'time_s',t,'elapsed_seconds',toc(started), ...
                    'checked_constraints',checked,'position_radius_m',radius');
                writeJson(fullfile(out,'progress.json'),progress);
            end
            if mod(count,500)==0,saveAudit();end
        end
    end

    function Z=refreshFull(Z)
        oldc=center(Z);oldG=generators(Z);
        reduced=cf_refresh_scaled(project(Z,d.active));
        c=oldc; G=zeros(n,size(generators(reduced),2));G(:,1:size(oldG,2))=oldG;
        c(d.active)=center(reduced);G(d.active,:)=generators(reduced);
        lift=d.active(end-7:end);other=setdiff(1:n,lift);
        assert(isequal(c(other),oldc(other)) && isequal(G(other,1:size(oldG,2)),oldG(other,:)) ...
            && all(G(other,size(oldG,2)+1:end)==0,'all'), ...
            'Refresh changed plant, PID, held output, filter, or clock coordinates');
        Z=zonotope(c,G);
    end

    function upper=upperAffine(Z,H)
        M=H(:,1:n)*S;b=H(:,end);
        upper=M*center(Z)+b+sum(abs(M*generators(Z)),2);
    end

    function saveAudit
        times=call_time(1:count);transitions=selected(1:count);
        before_lo=pre_lo(:,1:count);before_hi=pre_hi(:,1:count);
        after_lo=post_lo(:,1:count);after_hi=post_hi(:,1:count);
        position_indices=d.position_indices;
        save(fullfile(out,'controller_audit.mat'),'times','transitions','before_lo','before_hi', ...
            'after_lo','after_hi','count','checked','identityCount','maxSite','maxMotorExcess', ...
            'full_indices','position_indices','-v7');
    end
end

function dx=quadFlow(x,u,active,clockIndex,scale)
dx=0*x;dx(active)=cf_nonlinear_scaled(x(active),u);dx(clockIndex)=1/scale(clockIndex);
end

function writeJson(path,data)
f=fopen(path,'w');assert(f>=0);fprintf(f,'%s\n',jsonencode(data,PrettyPrint=true));fclose(f);
end
