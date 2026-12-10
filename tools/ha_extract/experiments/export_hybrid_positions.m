function export_hybrid_positions(R,out,duration,h)
% Export projected CORA sets on the requested time grid. Ignore stored flow
% after a mandatory clock jump: those sets are past the source invariant.
directions=[];
for a=-1:1,for b=-1:1,for c=-1:1
    if a~=0 || b~=0 || c~=0,v=[a,b,c];directions(end+1,:)=v/norm(v);end %#ok<AGROW>
end,end,end
times=(0:round(duration/h))*h; support=-inf(26,numel(times));
lo=inf(3,numel(times));hi=-lo;coverage=zeros(1,numel(times));
tube_lo=inf(3,numel(times)-1);tube_hi=-tube_lo;tube_coverage=zeros(1,numel(times)-1);
for i=1:numel(R)
    children=find(arrayfun(@(r) r.parent==i,R));stop=duration;
    for child=children(:)'
        stop=min(stop,scalarTime(R(child).timePoint.time{1}));
    end
    for j=1:numel(R(i).timePoint.set)
        t=scalarTime(R(i).timePoint.time{j});
        if t>stop+1e-9 || t>duration+1e-9,continue;end
        k=round(t/h)+1;assert(abs(times(k)-t)<1e-8);
        Z=R(i).timePoint.set{j};c=center(Z);G=generators(Z);
        support(:,k)=max(support(:,k),directions*c+sum(abs(directions*G),2));
        I=interval(Z);lo(:,k)=min(lo(:,k),infimum(I));hi(:,k)=max(hi(:,k),supremum(I));
        coverage(k)=coverage(k)+1;
    end
    if isempty(R(i).timeInterval),continue;end
    for j=1:numel(R(i).timeInterval.set)
        tt=R(i).timeInterval.time{j};a=infimum(tt);b=supremum(tt);
        if b>stop+1e-9 || b>duration+1e-9 || b<=a,continue;end
        first=round(a/h)+1;last=round(b/h);
        I=interval(R(i).timeInterval.set{j});
        for k=first:last
            tube_lo(:,k)=min(tube_lo(:,k),infimum(I));tube_hi(:,k)=max(tube_hi(:,k),supremum(I));
            tube_coverage(k)=tube_coverage(k)+1;
        end
    end
end
save(fullfile(out,'position_bounds.mat'),'times','directions','support','lo','hi','coverage', ...
    'tube_lo','tube_hi','tube_coverage','h','-v7');
assert(all(coverage>0),'Some requested time-point sets are missing');
assert(all(tube_coverage>0),'Some requested time-interval sets are missing');
end

function t=scalarTime(t)
if isa(t,'interval'),assert(rad(t)<1e-9);t=infimum(t);end
end
