"""Compare saved nonlinear CORA sets with the unchanged 1,000 C trajectories.

The displayed sets are 26-direction support-function outer polytopes of the
3D zonotope projections. This preserves more correlation than coordinate
boxes. Every supporting plane is computed from CORA, never from samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.spatial import ConvexHull,HalfspaceIntersection
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection,Poly3DCollection
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from plot_mc_reach_3d import BLUE,GREEN,RED,GRAY,box_mpl,configure,wire

ORANGE='#d58512'


def poly_geometry(D,b,c):
    r=b-D@c
    if r.min()<=0:raise ValueError('Degenerate support polytope')
    v=HalfspaceIntersection(np.column_stack((D,-r)),np.zeros(3)).intersections+c
    hull=ConvexHull(v)
    # Qhull triangulates planar faces. Keep only intersections of distinct faces.
    incident={}
    for i,face in enumerate(hull.simplices):
        for u,w in ((face[0],face[1]),(face[1],face[2]),(face[2],face[0])):
            edge=tuple(sorted((int(u),int(w))));incident.setdefault(edge,[]).append(i)
    edges=[]
    for edge,faces in incident.items():
        if len(faces)!=2 or np.linalg.norm(hull.equations[faces[0],:3]-hull.equations[faces[1],:3])>1e-6:
            edges.append(edge)
    return v,hull.simplices,np.array(edges)


def compare(directory,mc_dir,label):
    model=json.loads((directory/'model.json').read_text())
    config=json.loads((directory/f'{label}_config.json').read_text())
    run=json.loads((mc_dir/'run.json').read_text())
    old=json.loads((mc_dir/'comparison.json').read_text())
    old_arrays=np.load(mc_dir/'comparison_arrays.npz')
    data=loadmat(directory/f'{label}.mat')
    steps=int(data['completed_steps'].item());h=float(data['h'].item())
    if steps!=6000 or abs(steps*h-3)>1e-12:raise ValueError(f'Incomplete nonlinear reach: {steps*h} s')
    if data.get('failure',np.array([])).size:raise ValueError('Nonlinear reach reported failure')
    count=run['trajectories'];positions=np.memmap(mc_dir/'positions.bin',dtype='<f8',mode='r',shape=(count,6001,3))
    idx=[model['names'].index('plant.o'+str(i)) for i in (1,2,3)];sign=np.array([1,-1,-1])
    def bounds(prefix):
        a=data[prefix+'lo'][idx].T*sign;b=data[prefix+'hi'][idx].T*sign
        return np.minimum(a,b),np.maximum(a,b)
    lo,hi=bounds('');tl,th=bounds('tube_')
    D=data['directions'];support=data['pos_support'].T
    for axis in range(3):
        u=np.eye(3)[axis]
        pos=np.flatnonzero(np.all(np.isclose(D,u),axis=1))[0]
        neg=np.flatnonzero(np.all(np.isclose(D,-u),axis=1))[0]
        if max(np.max(abs(support[:,pos]-hi[:,axis])),np.max(abs(-support[:,neg]-lo[:,axis])))>1e-10:
            raise AssertionError('CORA projection support and coordinate hull disagree')
    tolerance=1e-7
    excess=np.full((count,steps+1),-np.inf)
    for direction,b in zip(D,support.T):
        excess=np.maximum(excess,np.einsum('ijk,k->ij',positions,direction)-b)
    outside=excess>tolerance
    tube_excess=np.maximum(tl[None,:,:]-positions,positions-th[None,:,:]).max(axis=2)
    tube_outside=tube_excess>tolerance
    worst=np.unravel_index(excess.argmax(),excess.shape)
    summary={'duration_s':3,'trajectories':count,'initial_radius':model['initial_radius'],
             'initial_centre_firmware_m':[0,0,.5],'seed':run['seed'],
             'same_MC_file':str(mc_dir/'positions.bin'),
             'MC_sha256':hashlib.sha256((mc_dir/'positions.bin').read_bytes()).hexdigest(),
             'time_point_comparison':{'sample_period_s':h,'samples_checked':int(outside.size),
                 'contained_trajectories':int((~outside.any(axis=1)).sum()),
                 'outside_trajectories':int(outside.any(axis=1).sum()),'outside_samples':int(outside.sum()),
                 'maximum_support_excess_m':float(max(0,excess.max())),
                 'minimum_support_margin_m':float(-excess.max()),'tolerance_m':tolerance,
                 'closest_trajectory_id_1based':int(worst[0]+1),'closest_time_s':float(worst[1]*h)},
             'tube_comparison':{'sample_period_s':h,'outside_trajectories':int(tube_outside.any(axis=1).sum()),
                                'outside_samples':int(tube_outside.sum()),'maximum_coordinate_excess_m':float(max(0,tube_excess.max()))},
             'previous_linear_result':old['nonlinear_C_vs_CORA_time_points'],
             'CORA_elapsed_s':float(data['elapsed_seconds'].item()),
             'nominal_branch_and_motor_checks':int(data['checked'].item()),
             'maximum_nominal_constraint_residual':float(data['max_site'].item()),
             'final_position_lo_m':lo[-1].tolist(),'final_position_hi_m':hi[-1].tolist(),
             'whole_horizon_lo_m':tl.min(axis=0).tolist(),'whole_horizon_hi_m':th.max(axis=0).tolist(),
             'construction':'CORA nonlinearSys conservative linearization with nonlinear remainder enclosures; fixed scheduled PID resets',
             'run_config':config,'source_result':str(directory/f'{label}.mat'),
             'displayed_set':'26 supporting halfspaces enclosing the CORA 3D zonotope projection',
             'scope':model,'finite_MC_is_not_universal_or_continuous_time_proof':True}
    (directory/'comparison.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(directory/'comparison_arrays.npz',time=np.arange(steps+1)*h,lo=lo,hi=hi,tube_lo=tl,tube_hi=th,
                        directions=D,support=support,outside=outside,excess=excess.max(axis=0),tube_outside=tube_outside)
    np.savetxt(directory/'containment_by_time.csv',np.column_stack((np.arange(steps+1)*h,outside.sum(axis=0),
                np.maximum(excess.max(axis=0),0),tube_outside.sum(axis=0),np.maximum(tube_excess.max(axis=0),0))),
               delimiter=',',header='time_s,point_outside_count,max_support_excess_m,tube_outside_count,max_tube_excess_m',comments='')
    return summary,positions,lo,hi,D,support,outside,old_arrays


def draw_poly(ax,D,b,c,scale=1,alpha=.025):
    v,faces,edges=poly_geometry(D,b,c);v=v*scale
    ax.add_collection3d(Poly3DCollection(v[faces],facecolors=GREEN,edgecolors='none',alpha=alpha))
    ax.add_collection3d(Line3DCollection(v[edges],colors=GREEN,linewidths=.9,alpha=.75))


def static(directory,summary,pos,lo,hi,D,support,outside,old):
    count=len(pos);q=int(round(summary['previous_linear_result']['worst']['time_s']/.0005))
    centre=(lo+hi)/2
    fig=plt.figure(figsize=(15,8.6),facecolor='white')
    ax=fig.add_axes([.025,.20,.47,.61],projection='3d');zoom=fig.add_axes([.52,.20,.45,.61],projection='3d')
    ax.add_collection3d(Line3DCollection(np.asarray(pos[:,::20]),colors=BLUE,linewidths=.55,alpha=.11))
    for t in (0,.25,.5,.9,1.5,3):
        k=int(round(t/.0005));draw_poly(ax,D,support[k],centre[k],alpha=.006)
    sampled=pos[:,::20]
    configure(ax,np.minimum(lo.min(axis=0),sampled.min(axis=(0,1))),np.maximum(hi.max(axis=0),sampled.max(axis=(0,1))),'m')
    ax.set_title('All 1,000 trajectories · 0–3 s',loc='left',pad=16,fontweight='bold',fontsize=12)
    draw_poly(zoom,D,support[q],centre[q],scale=1000,alpha=.025)
    xyz=pos[:,q]*1000
    was_outside=old['point_outside'][:,q//2]
    zoom.scatter(*xyz[~was_outside].T,color=BLUE,s=9,alpha=.5,depthshade=False)
    zoom.scatter(*xyz[was_outside].T,color=ORANGE,s=23,alpha=.95,depthshade=False)
    # The old affine set is shown as a dashed wire box for comparison.
    from plot_mc_reach_3d import vertices,EDGES
    v=vertices(old['point_lo'][q//2]*1000,old['point_hi'][q//2]*1000)
    zoom.add_collection3d(Line3DCollection([v[[i,j]] for i,j in EDGES],colors=GRAY,linewidths=1,linestyles='--',alpha=.8))
    if outside[:,q].any():zoom.scatter(*xyz[outside[:,q]].T,color=RED,s=40,depthshade=False)
    configure(zoom,np.minimum(lo[q]*1000,xyz.min(axis=0)),np.maximum(hi[q]*1000,xyz.max(axis=0)),'mm')
    zoom.set_title(f'Same-time comparison · t = {q*.0005:.3f} s',loc='left',pad=16,fontweight='bold',fontsize=12)
    zoom.text2D(.02,.99,f'Outside previous linear set: {was_outside.sum()}\nOutside new nonlinear enclosure: {outside[:,q].sum()}',
                transform=zoom.transAxes,va='top',fontsize=10,color='#156655')
    fig.text(.045,.945,'Nonlinear quadrotor reachability · 3 seconds',fontsize=22,weight='bold',color='#142338')
    fig.text(.045,.893,'Same 1,000 original C trajectories · full nonlinear rigid-body dynamics in CORA\n'
             'Initial uncertainty: position ±10 cm · attitude ±1° · velocity ±0.1 m/s · angular rate ±1°/s',
             fontsize=10.5,color=GRAY,linespacing=1.6)
    fig.legend(handles=[Line2D([],[],color=BLUE,lw=1.5,label='Original C + nonlinear plant'),
                        Line2D([],[],color=GREEN,lw=1.5,label='New nonlinear CORA enclosure'),
                        Line2D([],[],color=GRAY,lw=1,ls='--',label='Previous linear set'),
                        Line2D([],[],color=ORANGE,lw=0,marker='o',markersize=5,label='Previously outside')],
               loc='lower center',bbox_to_anchor=(.5,.135),ncol=4,frameon=False,fontsize=9)
    result=summary['time_point_comparison']
    fig.text(.045,.105,f'{result["contained_trajectories"]:,} / {count:,} trajectories contained at all checked times · '
             f'{result["samples_checked"]:,} samples checked at 0.5 ms intervals',fontsize=11,color='#142338',weight='bold')
    fig.text(.045,.058,'Green surfaces: 26-plane outer projections of CORA zonotopes, constructed without Monte Carlo data.\n'
             'Nonlinear remainder bounds are included. Integer truncation and float32 rounding are not certified by this model.',
             fontsize=9.5,color=GRAY,linespacing=1.5)
    for ext in ('png','pdf'):fig.savefig(directory/f'nonlinear_mc_3d.{ext}',dpi=190)
    plt.close(fig)
    times=np.arange(6001)*.0005
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for j,axis in enumerate(axes):
        axis.fill_between(times,lo[:,j],hi[:,j],color=GREEN,alpha=.18,label='Nonlinear CORA enclosure')
        axis.plot(times,lo[:,j],color=GREEN,lw=.9);axis.plot(times,hi[:,j],color=GREEN,lw=.9)
        axis.plot(times,pos[:,:,j].min(axis=0),color=BLUE,lw=1,label='1,000 C trajectories: coordinate envelope')
        axis.plot(times,pos[:,:,j].max(axis=0),color=BLUE,lw=1)
        axis.plot(times[::2],old['point_lo'][:,j],color=GRAY,lw=.7,ls='--',label='Previous linear bounds')
        axis.plot(times[::2],old['point_hi'][:,j],color=GRAY,lw=.7,ls='--')
        axis.set_ylabel(f'{"xyz"[j]} (m)');axis.grid(alpha=.2)
    axes[0].legend(loc='lower right',fontsize=8)
    axes[-1].set_xlabel('Time (s)');axes[-1].set_xlim(0,3)
    fig.suptitle('Nonlinear position reachability and the unchanged C Monte Carlo trajectories',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(directory/'nonlinear_position_bounds.png',dpi=180);plt.close(fig)


def interactive(directory,summary,pos,lo,hi,D,support,outside,old):
    count=len(pos);worst=int(round(summary['previous_linear_result']['worst']['time_s']/.0005))
    samples=sorted(set(range(0,6001,50))|{worst})
    centres=(lo+hi)/2
    def poly_traces(q):
        v,f,e=poly_geometry(D,support[q],centres[q]);segments=[]
        for i,j in e:segments.extend([v[i],v[j],[np.nan]*3])
        edges=np.asarray(segments)
        return [go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],color=GREEN,
                          opacity=.09,hoverinfo='skip',showlegend=False),
                go.Scatter3d(x=edges[:,0],y=edges[:,1],z=edges[:,2],mode='lines',line={'color':GREEN,'width':3},
                             name='Nonlinear CORA enclosure',hoverinfo='skip')]
    fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'},{'type':'scene'}]],
                     subplot_titles=['All 1,000 original C trajectories · 0–3 s','Same-time comparison'],horizontal_spacing=.045)
    trails=np.full((count,152,3),np.nan);trails[:,:151]=np.round(pos[:,::40],8);flat=trails.reshape(-1,3)
    fig.add_trace(go.Scatter3d(x=flat[:,0],y=flat[:,1],z=flat[:,2],mode='lines',line={'color':BLUE,'width':1},
                              opacity=.14,name='Native C paths',hoverinfo='skip'),row=1,col=1)
    for i,t in enumerate((0,.25,.5,.9,1.5,3)):
        edge=poly_traces(int(round(t/.0005)))[1];edge.showlegend=i==0;fig.add_trace(edge,row=1,col=1)
    start=len(fig.data)
    def points(q,mask,color,name,size):
        xyz=np.round(pos[mask,q],8)
        return go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',marker={'color':color,'size':size,'opacity':.85},
                            name=name,customdata=np.flatnonzero(mask)+1,
                            hovertemplate='Run %{customdata}<br>x=%{x:.6f} m<br>y=%{y:.6f} m<br>z=%{z:.6f} m<extra>%{fullData.name}</extra>')
    def at(q):
        poly=poly_traces(q);poly[1].showlegend=False
        prev=old['point_outside'][:,q//2]
        old_box=wire(old['point_lo'][q//2],old['point_hi'][q//2],name='Previous linear set')
        old_box.line={'color':GRAY,'width':2,'dash':'dash'}
        return [*poly,old_box,points(q,~prev & ~outside[:,q],BLUE,'Inside nonlinear enclosure',3),
                points(q,prev & ~outside[:,q],ORANGE,'Previously outside; now inside',4),
                points(q,outside[:,q],RED,'Outside nonlinear enclosure',5)]
    for trace in at(worst):fig.add_trace(trace,row=1,col=2)
    annotations=list(fig.layout.annotations)
    def ann(q):
        return [*annotations,dict(x=.76,y=1.015,xref='paper',yref='paper',showarrow=False,
                 text=f't = {q*.0005:.3f} s &nbsp; | &nbsp; outside nonlinear set: {outside[:,q].sum()} / {count}',
                 font={'size':14,'color':GREEN if not outside[:,q].any() else RED})]
    def ranges(q):
        lower=np.minimum(lo[q],pos[:,q].min(axis=0));upper=np.maximum(hi[q],pos[:,q].max(axis=0));pad=np.maximum((upper-lower)*.12,.0002)
        return {f'{name}axis':{'range':[float(lower[j]-pad[j]),float(upper[j]+pad[j])],'title':f'{name} (m)'} for j,name in enumerate('xyz')}
    frames=[]
    for q in samples:
        data=at(q)
        for tr in data:tr.scene='scene2'
        frames.append(go.Frame(name=f'{q*.0005:.3f}',data=data,traces=list(range(start,start+6)),
                               layout={'scene2':ranges(q),'annotations':ann(q)}))
    fig.frames=frames
    scene={'aspectmode':'data','camera':{'eye':{'x':1.5,'y':-1.8,'z':1.25}},
           **{f'{name}axis':{'title':f'{name} (m)','backgroundcolor':'#f5f7fb','gridcolor':'#dbe3ef','showbackground':True} for name in 'xyz'}}
    fig.update_layout(template='plotly_white',height=790,
           title={'text':'Nonlinear quadrotor reachability vs the same 1,000 C trajectories<br>'
                  '<sup>3 seconds · position ±10 cm · attitude ±1° · velocity ±0.1 m/s · angular rate ±1°/s</sup>',
                  'x':.035,'font':{'size':22}},scene=scene,scene2={**scene,**ranges(worst)},annotations=ann(worst),
           margin={'l':20,'r':20,'t':140,'b':115},legend={'orientation':'h','y':-.15,'x':.03},
           sliders=[{'active':samples.index(worst),'x':.53,'len':.44,'y':0,'pad':{'t':30},'currentvalue':{'prefix':'Time (s): '},
                     'steps':[{'label':f'{q*.0005:.3f}','method':'animate','args':[[f'{q*.0005:.3f}'],
                        {'mode':'immediate','frame':{'duration':0,'redraw':True},'transition':{'duration':0}}]} for q in samples]}],
           updatemenus=[{'type':'buttons','showactive':False,'x':.53,'y':-.10,'direction':'right','buttons':[
               {'label':'Play','method':'animate','args':[None,{'fromcurrent':True,'frame':{'duration':110,'redraw':True},'transition':{'duration':0}}]},
               {'label':'Pause','method':'animate','args':[[None],{'mode':'immediate','frame':{'duration':0,'redraw':False}}]}]}])
    path=directory/'nonlinear_mc_3d.html'
    fig.write_html(path,include_plotlyjs=True,auto_play=False,config={'responsive':True,'displaylogo':False})
    result=summary['time_point_comparison']
    note=f'''<div style="font:15px/1.6 system-ui,sans-serif;max-width:1300px;margin:0 auto 30px;padding:16px 28px;background:#f3f6fa;border-radius:10px">
<b>Nonlinear comparison:</b> {result['contained_trajectories']} / {count} trajectories contained at all {6001:,} checked times (0.5 ms spacing).
The same simulation file and initial samples from the previous experiment are reused.<br>
Green: 26 supporting halfspaces enclosing each CORA nonlinear zonotope projection. Gray: previous hover-linearized set.
Orange: points that left the previous linear set but are inside the new nonlinear enclosure. Red: points outside the new enclosure.<br>
Full nonlinear rigid-body and sensor-transform remainder bounds are included; controller branches and the actuator's unsaturated domain are checked on sets.
Integer truncation and float32 arithmetic errors are not certified by this continuous model. Finite Monte Carlo containment does not prove inclusion for every initial state.
Drag to rotate, scroll to zoom, and use the time slider for matching-time comparisons. The right view rescales with time.
</div>'''
    path.write_text(path.read_text().replace('</body>',note+'</body>'))


def main(directory,mc_dir,label):
    result=compare(directory,mc_dir,label)
    static(directory,*result)
    interactive(directory,*result)
    summary=result[0]
    print(json.dumps({k:v for k,v in summary.items() if k!='scope'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reach-dir',type=Path,required=True);parser.add_argument('--mc-dir',type=Path,required=True)
    parser.add_argument('--label',default='nonlinear_refined')
    args=parser.parse_args();main(args.reach_dir.resolve(),args.mc_dir.resolve(),args.label)
