function test_hybrid_clock_refinement
% Regression checks for the experimental CORA extension.
% A contained point set must be unchanged; partial intersections must still
% use the ordinary guard algorithm. A complete analytic HA checks that
% storage projection does not change the full-state transition computation.
sys=linearSys(zeros(3),zeros(3,1));
g=polytope([1,0,0],10,[0,0,1],1);
loc=location('test',fullspace(3),transition(g,linearReset(eye(3)),1),sys);
Z=zonotope([0;0;1],[1,.4;.3,1;0,0]);
R=reachSet(struct('set',{{Z}},'time',{{1}}),[]);
o=struct('guardIntersect','zonoGirard','enclose',{{'pca'}}, ...
    'guardOrder',5,'reductionTechnique','girard', ...
    'hybridExtension',struct('containedTimePoint',true));
p=struct('U',zonotope(0),'R0',Z);
A=guardIntersect(loc,1,1,'time-point',R,p,o);
assert(isequal(center(A{1}),center(Z)) && isequal(generators(A{1}),generators(Z)));
for kind=1:2
    if kind==1
        Z=zonotope([0;0;1],[1,.4,0;.3,1,0;0,0,.1]);
    else
        g=polytope([1,0,0],0,[0,0,1],1);
        loc=location('test',fullspace(3),transition(g,linearReset(eye(3)),1),sys);
        Z=zonotope([0;0;1],[1,.4;.3,1;0,0]);
    end
    R=reachSet(struct('set',{{Z}},'time',{{1}}),[]);
    A=guardIntersect(loc,1,1,'time-point',R,p,o);
    old=o; old.hybridExtension.containedTimePoint=false;
    B=guardIntersect(loc,1,1,'time-point',R,p,old);
    assert(isequal(center(A{1}),center(B{1})) && isequal(generators(A{1}),generators(B{1})));
end
calls=0;
flow=linearSys(zeros(2),zeros(2,1),[0;1]);
guard=polytope(zeros(0,2),zeros(0,1),[0,1],.1);
reset=linearReset(diag([.9,0]));
loc=location('periodic',polytope([0,1],.1),transition(guard,reset,1),flow);
ha=hybridAutomaton('analytic_clock_test',loc);
p=struct('R0',zonotope([0;0],[1;0]),'startLoc',1,'finalLoc',0,'tFinal',.35,'U',zonotope(0));
o=struct('timeStep',.01,'taylorTerms',4,'zonotopeOrder',20, ...
    'guardIntersect','zonoGirard','enclose',{{'pca'}},'guardOrder',5,'verbose',false);
o.hybridExtension=struct('containedTimePoint',true,'transitionHook',@observe,'outputProjection',[1,0]);
R=reach(ha,p,o);
assert(calls==3,'The analytic HA must take three clock transitions');
last=R(end).timePoint.set{end}; I=interval(last);
assert(dim(last)==1,'Only the stored result is projected');
assert(abs(infimum(I)+.9^3)<1e-9 && abs(supremum(I)-.9^3)<1e-9);
fprintf('Hybrid refinement regression checks passed: containment, partial guards, analytic HA, output projection.\n');

    function Z=observe(stage,Z,~,~,context)
        assert(context.guardIdentity,'Analytic timer must preserve the point set');
        assert(dim(Z)==2,'Transition computation must retain both states');
        if strcmp(stage,'after'),calls=calls+1;end
    end
end
