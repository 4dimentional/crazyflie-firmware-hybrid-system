"""Standalone scientific plots of time-aligned C Monte Carlo / CORA results.

Run in a clean plotting environment with numpy, matplotlib and plotly.
Binary position arrays are float64, shape (trajectory, time, xyz).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BLUE='#2864be'; GREEN='#079b7a'; RED='#dc3545'; GRAY='#637083'
BITS=np.array(list(itertools.product([0,1],repeat=3)))
EDGES=[(i,j) for i in range(8) for j in range(i+1,8) if np.sum(BITS[i]!=BITS[j])==1]
FACES=[[0,4,6,2],[1,3,7,5],[0,1,5,4],[2,6,7,3],[0,2,3,1],[4,5,7,6]]
TRIANGLES=np.array([(face[0],face[1],face[2]) for face in FACES]+[(face[0],face[2],face[3]) for face in FACES])


def vertices(lo,hi):return lo+(hi-lo)*BITS


def box_mpl(ax,lo,hi,alpha=0.035,width=1.0):
    v=vertices(lo,hi)
    ax.add_collection3d(Poly3DCollection([v[f] for f in FACES],facecolors=GREEN,
                                        edgecolors='none',alpha=alpha))
    ax.add_collection3d(Line3DCollection([v[[i,j]] for i,j in EDGES],colors=GREEN,
                                        linewidths=width,alpha=0.65))


def configure(ax,lo,hi,units):
    span=hi-lo;pad=np.maximum(span*.10,.0002 if units=='m' else .2)
    for setter,i in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),range(3)):
        setter(lo[i]-pad[i],hi[i]+pad[i])
    ax.set_box_aspect(span+2*pad)
    for axis,label in zip((ax.xaxis,ax.yaxis,ax.zaxis),'xyz'):
        axis.set_label_text(f'{label} ({units})')
        axis.labelpad=9
        axis.set_pane_color((.97,.98,1,1))
        axis._axinfo['grid']['color']=(.84,.87,.91,.7)
    ax.tick_params(labelsize=8,pad=2)
    ax.view_init(elev=24,azim=-56)


def static_figures(directory,summary,a,positions):
    point=summary['nonlinear_C_vs_CORA_time_points'];count=len(positions)
    worst=int(round(point['worst']['time_s']/.001));k=2*worst
    outside=a['point_outside'][:,worst]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig=plt.figure(figsize=(15,8.6),facecolor='white')
    ax=fig.add_axes([.025,.20,.47,.61],projection='3d')
    zoom=fig.add_axes([.52,.20,.45,.61],projection='3d')
    # All trajectories are shown; only rendering is decimated to 10 ms.
    ax.add_collection3d(Line3DCollection(np.asarray(positions[:,::20]),colors=BLUE,linewidths=.55,alpha=.10))
    for t in (0,.25,.5,.75,1.5,3):
        q=int(round(t/.001));box_mpl(ax,a['point_lo'][q],a['point_hi'][q],alpha=.007,width=.65)
    bad_i,bad_t=np.where(a['point_outside'][:,::10])
    bad=positions[bad_i,20*bad_t]
    ax.scatter(*bad.T,color=RED,s=2,alpha=.7,depthshade=False)
    ax.scatter([0],[0],[.5],marker='*',s=85,color='#142338',depthshade=False)
    configure(ax,np.minimum(a['tube_lo'].min(axis=0),positions[:,::20].min(axis=(0,1))),
              np.maximum(a['tube_hi'].max(axis=0),positions[:,::20].max(axis=(0,1))),'m')
    ax.set_title('All 1,000 trajectories · 0–3 s',loc='left',pad=16,fontweight='bold',fontsize=12)
    scale=1000.0;lo=a['point_lo'][worst]*scale;hi=a['point_hi'][worst]*scale
    xyz=positions[:,k]*scale
    box_mpl(zoom,lo,hi,alpha=.035,width=1.2)
    zoom.scatter(*xyz[~outside].T,color=BLUE,s=9,alpha=.45,depthshade=False)
    zoom.scatter(*xyz[outside].T,color=RED,s=23,alpha=1,depthshade=False)
    idx=point['worst']['trajectory_id_1based']-1
    zoom.scatter(*xyz[idx],color=RED,s=90,marker='*',edgecolors='#7f1d1d',depthshade=False)
    nearest=np.clip(xyz[idx],lo,hi)
    zoom.plot(*np.stack((nearest,xyz[idx])).T,color=RED,linewidth=2.8)
    configure(zoom,np.minimum(lo,xyz.min(axis=0)),np.maximum(hi,xyz.max(axis=0)),'mm')
    zoom.set_title(f'Same-time comparison · t = {point["worst"]["time_s"]:.3f} s',
                   loc='left',pad=16,fontweight='bold',fontsize=12)
    zoom.text2D(.02,.99,f'{outside.sum()} / {count} points outside at this instant\n'
                f'Largest boundary excess: {point["maximum_coordinate_excess_m"]*1000:.3f} mm',
                transform=zoom.transAxes,va='top',fontsize=10,color='#9f2330')
    fig.text(.045,.945,'1,000 closed-loop simulations vs CORA',fontsize=22,weight='bold',color='#142338')
    fig.text(.045,.893,'Original C PID + actuator + nonlinear rigid body  |  Position hold at (0, 0, 0.5 m)\n'
             'Initial uncertainty: position ±10 cm · attitude ±1° · velocity ±0.1 m/s · angular rate ±1°/s',
             fontsize=10.5,color=GRAY,linespacing=1.6)
    fig.legend(handles=[Line2D([],[],color=BLUE,lw=1.5,label='Native C trajectories / points'),
                        Line2D([],[],color=GREEN,lw=1.5,label='CORA position sets (selected times on left)'),
                        Line2D([],[],color=RED,marker='o',lw=0,markersize=5,label='Outside the set at the same time')],
               loc='lower center',bbox_to_anchor=(.5,.135),ncol=3,frameon=False,fontsize=9.5)
    fig.text(.045,.105,f'Native C + nonlinear plant: {point["contained_trajectories"]:,} / {count:,} contained at all 1 ms ticks. '
             f'Same affine model as CORA: {count:,} / {count:,} contained.',fontsize=11,color='#142338',weight='bold')
    fig.text(.045,.058,'The previous reachable set covers the hover-linearized model; nonlinear and quantization errors are excluded.\n'
             'Containment was checked at matching times. The full-path view alone does not establish containment.',
             fontsize=9.5,color=GRAY,linespacing=1.5)
    for ext in ('png','pdf'):fig.savefig(directory/f'monte_carlo_reach_3d.{ext}',dpi=190)
    plt.close(fig)

    # Small boundary differences are easier to assess in a separate time plot.
    fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True)
    t=a['time'];tt=t[::2]
    for j,axis in enumerate(axes):
        axis.fill_between(tt,a['point_lo'][:,j],a['point_hi'][:,j],color=GREEN,alpha=.16,label='CORA point-set bounds')
        axis.plot(tt,a['point_lo'][:,j],color=GREEN,lw=.8)
        axis.plot(tt,a['point_hi'][:,j],color=GREEN,lw=.8)
        axis.plot(t,positions[:,:,j].min(axis=0),color=BLUE,lw=1,label='Native C sample envelope')
        axis.plot(t,positions[:,:,j].max(axis=0),color=BLUE,lw=1)
        i,q=np.where(a['point_outside'])
        vals=positions[i,2*q,j]
        mask=(vals<a['point_lo'][q,j]-1e-7)|(vals>a['point_hi'][q,j]+1e-7)
        axis.scatter(tt[q[mask]],vals[mask],s=2,color=RED,zorder=5,label='Outside points' if j==0 else None)
        axis.set_ylabel(f'{"xyz"[j]} (m)');axis.grid(alpha=.2)
    axes[0].legend(loc='lower right',fontsize=9)
    axes[-1].set_xlabel('Time (s)');axes[-1].set_xlim(0,3)
    fig.suptitle('Time-aligned comparison: original C + nonlinear plant vs affine CORA reach',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(directory/'monte_carlo_position_bounds.png',dpi=180);plt.close(fig)


def mesh(lo,hi):
    v=vertices(lo,hi)
    return go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=TRIANGLES[:,0],j=TRIANGLES[:,1],k=TRIANGLES[:,2],
                     color=GREEN,opacity=.09,hoverinfo='skip',name='CORA position set',showlegend=False)


def wire(lo,hi,name='CORA position set',showlegend=True):
    v=vertices(lo,hi);segments=[]
    for i,j in EDGES:segments.extend([v[i],v[j],[np.nan]*3])
    v=np.array(segments)
    return go.Scatter3d(x=v[:,0],y=v[:,1],z=v[:,2],mode='lines',line={'color':GREEN,'width':3},
                       name=name,showlegend=showlegend,hoverinfo='skip')


def scatter(xyz,mask,color,name,size=3,ids=True):
    points=np.round(xyz[mask],8)
    return go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='markers',
                       marker={'color':color,'size':size,'opacity':.8},name=name,
                       customdata=np.flatnonzero(mask)+1,
                       hovertemplate='Run %{customdata}<br>x=%{x:.6f} m<br>y=%{y:.6f} m<br>z=%{z:.6f} m<extra>%{fullData.name}</extra>')


def interactive(directory,summary,a,positions,affine):
    count=len(positions);point=summary['nonlinear_C_vs_CORA_time_points']
    worst=int(round(point['worst']['time_s']/.001))
    samples=sorted(set(range(0,3001,25))|{worst,int(round(point['first_outside_time_s']/.001))})
    fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'},{'type':'scene'}]],
                      subplot_titles=['All 1,000 native C trajectories · 0–3 s','Same-time position set and samples'],
                      horizontal_spacing=.045)
    trails=np.full((count,152,3),np.nan)
    trails[:,:151]=np.round(positions[:,::40],8)
    flat=trails.reshape(-1,3)
    fig.add_trace(go.Scatter3d(x=flat[:,0],y=flat[:,1],z=flat[:,2],mode='lines',
                              line={'color':BLUE,'width':1},opacity=.14,name='Native C paths',hoverinfo='skip'),row=1,col=1)
    for j,t in enumerate((0,.25,.5,.75,1.5,3)):
        q=int(t/.001);fig.add_trace(wire(a['point_lo'][q],a['point_hi'][q],showlegend=j==0),row=1,col=1)
    bad_i,bad_t=np.where(a['point_outside'][:,::10]);bad=positions[bad_i,20*bad_t]
    fig.add_trace(go.Scatter3d(x=bad[:,0],y=bad[:,1],z=bad[:,2],mode='markers',
                              marker={'color':RED,'size':2},name='Outside samples on paths',hoverinfo='skip'),row=1,col=1)
    start=len(fig.data)
    def at(q):
        outside=a['point_outside'][:,q];xyz=positions[:,2*q]
        ref=scatter(affine[:,2*q],np.ones(count,dtype=bool),'#7c8797','Affine-model samples (toggle)',2)
        return [mesh(a['point_lo'][q],a['point_hi'][q]),
                wire(a['point_lo'][q],a['point_hi'][q],showlegend=False),
                scatter(xyz,~outside,BLUE,'Native C: inside'),
                scatter(xyz,outside,RED,'Native C: outside',4),ref]
    traces=at(worst);traces[-1].visible='legendonly'
    for trace in traces:fig.add_trace(trace,row=1,col=2)
    annotations=list(fig.layout.annotations)
    def annotations_at(q):
        count_out=int(a['point_outside'][:,q].sum())
        return [*annotations,dict(x=.76,y=1.015,xref='paper',yref='paper',showarrow=False,
                  text=f't = {q*.001:.3f} s &nbsp; | &nbsp; {count_out} / {count} outside',
                  font={'size':14,'color':RED if count_out else GREEN})]
    def ranges(q):
        xyz=positions[:,2*q];lo=np.minimum(a['point_lo'][q],xyz.min(axis=0));hi=np.maximum(a['point_hi'][q],xyz.max(axis=0))
        pad=np.maximum((hi-lo)*.12,.0002)
        return {f'{name}axis':{'range':[float(lo[j]-pad[j]),float(hi[j]+pad[j])],'title':f'{name} (m)'}
                for j,name in enumerate('xyz')}
    frames=[]
    for q in samples:
        updates=at(q)
        for trace in updates:trace.scene='scene2'
        frames.append(go.Frame(name=f'{q*.001:.3f}',data=updates,traces=list(range(start,start+5)),
                               layout={'scene2':ranges(q),'annotations':annotations_at(q)}))
    fig.frames=frames
    common_scene={'aspectmode':'data','camera':{'eye':{'x':1.5,'y':-1.8,'z':1.25}},
                  **{f'{name}axis':{'title':f'{name} (m)','backgroundcolor':'#f5f7fb',
                                    'gridcolor':'#dbe3ef','showbackground':True} for name in 'xyz'}}
    fig.update_layout(template='plotly_white',height=790,
          title={'text':'1,000 native C simulations vs CORA reachability<br>'
                 '<sup>Position ±10 cm · attitude ±1° · velocity ±0.1 m/s · angular rate ±1°/s · target (0, 0, 0.5 m)</sup>',
                 'x':.035,'font':{'size':23}},
          scene=common_scene,scene2={**common_scene,**ranges(worst)},annotations=annotations_at(worst),
          margin={'l':20,'r':20,'t':140,'b':115},legend={'orientation':'h','y':-.15,'x':.03},
          sliders=[{'active':samples.index(worst),'x':.53,'len':.44,'y':0,'pad':{'t':30},
                    'currentvalue':{'prefix':'Time (s): '},'steps':[
                        {'label':f'{q*.001:.3f}','method':'animate','args':[[f'{q*.001:.3f}'],
                           {'mode':'immediate','frame':{'duration':0,'redraw':True},'transition':{'duration':0}}]} for q in samples]}],
          updatemenus=[{'type':'buttons','showactive':False,'x':.53,'y':-.10,'direction':'right','buttons':[
              {'label':'Play','method':'animate','args':[None,{'fromcurrent':True,'frame':{'duration':110,'redraw':True},'transition':{'duration':0}}]},
              {'label':'Pause','method':'animate','args':[[None],{'mode':'immediate','frame':{'duration':0,'redraw':False}}]}]}])
    path=directory/'monte_carlo_reach_3d.html'
    fig.write_html(path,include_plotlyjs=True,full_html=True,auto_play=False,
                   config={'responsive':True,'displaylogo':False,'toImageButtonOptions':{'filename':'mc_cora_3d','scale':2}})
    note=f'''<div style="font:15px/1.6 system-ui,sans-serif;max-width:1300px;margin:0 auto 30px;padding:16px 28px;background:#f3f6fa;border-radius:10px">
<b>Result:</b> {point['contained_trajectories']} / {count} native C trajectories remain inside every checked CORA time-point set;
{point['outside_trajectories']} leave at least once. Maximum coordinate excess: {point['maximum_coordinate_excess_m']*1000:.3f} mm.
The same {count} initial samples propagated with the affine model all remain inside.<br>
Drag to rotate, scroll to zoom, and move the time slider for matching-time comparisons. Click the affine-model legend entry to display the control sample cloud.
The right view rescales with time. All coordinates are in metres, with z upward.<br>
The previous CORA result uses a hover-linearized plant and fixed nominal branches. Native C simulations include the original PID, actuator code and nonlinear rigid body,
with an ideal estimator and no motor lag. RTOS and estimator software are not simulated.
Checks use 1 ms point sets and 0.5 ms samples of continuous tube bounds; a finite Monte Carlo check is not a proof for every initial condition.
</div>'''
    text=path.read_text();path.write_text(text.replace('</body>',note+'</body>'))


def main(directory):
    summary=json.loads((directory/'comparison.json').read_text())
    count=summary['experiment']['trajectories']
    a=np.load(directory/'comparison_arrays.npz')
    positions=np.memmap(directory/'positions.bin',dtype='<f8',mode='r',shape=(count,6001,3))
    affine=np.memmap(directory/'affine_positions.bin',dtype='<f8',mode='r',shape=(count,6001,3))
    static_figures(directory,summary,a,positions)
    interactive(directory,summary,a,positions,affine)
    print('Saved 3D PNG/PDF, interactive HTML, and time-aligned coordinate plot.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    main(parser.parse_args().directory.resolve())
