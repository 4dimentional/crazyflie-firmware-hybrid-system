function result=check_hybrid_zonotope_membership(out,mcDir,horizon)
% Sufficient numerical membership certificates in the saved CORA zonotopes.
% For Z=c+G[-1,1]^m, a right inverse L gives G*L=I. Therefore a point p
% belongs to Z whenever |L*(p-c)|<=1. No outer plotting polytope is used.
% An unsuccessful certificate means UNKNOWN, never "outside".
if nargin<3,horizon=3;end
started=tic;
% Windows HDF5 cannot lock files on the WSL UNC mount. Read a private local
% copy; the saved result in the experiment directory remains untouched.
temp=[tempname,'.mat'];
[ok,message]=copyfile(fullfile(out,'position_sets.mat'),temp);assert(ok,message);
cleanup=onCleanup(@() delete(temp));
loaded=load(temp,'R');R=loaded.R;clear cleanup;
meta=jsondecode(fileread(fullfile(mcDir,'run.json')));
nt=round(meta.duration_s/meta.output_sample_period_s)+1;ns=meta.trajectories;
f=fopen(fullfile(mcDir,'positions.bin'),'rb');assert(f>=0);
raw=fread(f,inf,'double=>double',0,'ieee-le');fclose(f);
assert(numel(raw)==3*nt*ns);
positions=permute(reshape(raw,[3,nt,ns]),[1,3,2]);clear raw;
h=meta.output_sample_period_s; nk=round(horizon/h)+1;
seen=false(1,nk);certified=false(ns,nk);margin=nan(1,nk);
inverseResidual=nan(1,nk);boundMargin=nan(1,nk);
boxCertified=false(1,nk);pointwiseRequired=0;
% Each location has at most one active successor in this certified run.
stop=horizon*ones(1,numel(R));
for i=1:numel(R)
    if R(i).parent>0
        t=scalarTime(R(i).timePoint.time{1});
        stop(R(i).parent)=min(stop(R(i).parent),t);
    end
end
for i=1:numel(R)
    for j=1:numel(R(i).timePoint.set)
        t=scalarTime(R(i).timePoint.time{j});
        if t>stop(i)+1e-9 || t>horizon+1e-9,continue;end
        k=round(t/h)+1;assert(abs(t-(k-1)*h)<1e-8);
        if seen(k),continue;end
        seen(k)=true;
        Z=R(i).timePoint.set{j};c=center(Z);G=generators(Z);
        assert(size(G,1)==3);
        lengths=sqrt(sum(G.^2,1));G=G(:,lengths>0);lengths=lengths(lengths>0);
        % Weight by generator length rather than length squared. For an
        % axis-aligned box this reaches its full width, including collinear
        % generators, while remaining a right inverse for a general set.
        weighted=G./lengths; gram=G*weighted';
        assert(rcond(gram)>1e-12,'Ill-conditioned certificate basis');
        L=weighted'/gram;
        inverseResidual(k)=norm(G*L-eye(3),inf);
        assert(inverseResidual(k)<1e-10,'Invalid numerical right inverse');
        P=positions(:,:,k);low=min(P,[],2);high=max(P,[],2);
        mid=(low+high)/2;radius=(high-low)/2;
        bound=max(abs(L*(mid-c))+abs(L)*radius);
        boundMargin(k)=1-bound;
        if bound<=1-1e-8
            certified(:,k)=true;boxCertified(k)=true;margin(k)=1-bound;
        else
            pointwiseRequired=pointwiseRequired+1;
            coefficients=L*(P-c);
            largest=max(abs(coefficients),[],1);
            certified(:,k)=largest'<=1-1e-8;
            margin(k)=1-max(largest);
        end
    end
end
assert(all(seen),'Missing time-point sets for membership checking');
result=struct('method','Weighted right inverse: G*L=I and |L*(p-c)|<1', ...
    'set_checked','Actual saved 3D CORA zonotope projection, not the 26-plane plotting enclosure', ...
    'duration_s',horizon,'sample_period_s',h,'trajectories',ns,'time_points',nk, ...
    'samples',numel(certified),'certified_samples',sum(certified,'all'), ...
    'uncertified_samples',sum(~certified,'all'), ...
    'fully_certified_trajectories',sum(all(certified,2)), ...
    'all_samples_certified',all(certified,'all'), ...
    'time_points_with_entire_sample_box_certified',sum(boxCertified), ...
    'time_points_checked_individually',pointwiseRequired, ...
    'minimum_coefficient_margin',min(margin), ...
    'maximum_right_inverse_residual',max(inverseResidual), ...
    'coefficient_safety_margin',1e-8,'elapsed_seconds',toc(started), ...
    'scope','Numerical membership check of finite saved samples; not a proof for all initial states or between samples');
save(fullfile(out,'zonotope_membership.mat'),'certified','margin','boundMargin','boxCertified', ...
    'inverseResidual','seen','-v7');
f=fopen(fullfile(out,'zonotope_membership.json'),'w');assert(f>=0);
fprintf(f,'%s\n',jsonencode(result,PrettyPrint=true));fclose(f);
fprintf('%s\n',jsonencode(result,PrettyPrint=true));
end

function t=scalarTime(t)
if isa(t,'interval'),assert(rad(t)<1e-9);t=infimum(t);end
end
