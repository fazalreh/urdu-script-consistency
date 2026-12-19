"""Dot plot, one panel per model: RankC per condition pair under mean vs sum scoring. usage: fig_pairs.py PREFIX=TITLE [PREFIX=TITLE]"""
import sys,json,pathlib,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':8,'pdf.fonttype':42})
rows=[('ur','ur_deva','Ur-Arab / Ur-Deva'),('ur','ur_roman','Ur-Arab / Ur-Rom'),('ur','ur_roman_p','Ur-Arab / Ur-RomP'),('ur_deva','ur_roman','Ur-Deva / Ur-Rom'),('hi','ur_deva','Hindi / Ur-Deva'),('en','ur','English / Ur-Arab'),('en','ur_deva','English / Ur-Deva'),('en','ur_roman','English / Ur-Rom'),('en','ur_roman_p','English / Ur-RomP')]
P=[x.split('=') for x in sys.argv[1:]]; n=len(rows); ys=[n-1-k-(0.35 if k>=5 else 0) for k in range(n)]
f,axs=plt.subplots(1,len(P),figsize=(3.45,1.9),sharey=True,gridspec_kw={'wspace':.1},squeeze=False)
for ax,(pre,t) in zip(axs[0],P):
    a=json.load(open(R/'results'/f'{pre}report_numbers.json',encoding='utf8'))
    g=lambda s,x,y:a['rc'].get(f'{s}|{x}|{y}') or a['rc'][f'{s}|{y}|{x}']
    for Y,(x,y,l) in zip(ys,rows):
        for d,dy,c,mk in ((g('mean',x,y),.14,'#2a78d6','o'),(g('sum',x,y),-.14,'#eb6834','s')):
            ax.plot(d['rel'],[Y+dy]*2,color=c,lw=1,alpha=.55,solid_capstyle='round'); ax.plot(d['mean'],Y+dy,mk,color=c,ms=3.8,mec='white',mew=.6,label=('Mean rule (authors)' if mk=='o' else 'Sum rule (ablation)') if Y==ys[0] else None)
    ax.axvline(100*a['floor'],color='#52514e',lw=.9,ls=(0,(4,3)))
    ax.set_yticks(ys,[r[2] for r in rows]); ax.set_xlim(0,63); ax.set_ylim(-.9,n-.4); ax.set_xticks([0,20,40,60]); ax.set_title(t,fontsize=8,pad=3)
    ax.grid(axis='x',color='#e6e5e1',lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ('top','right','left'): ax.spines[s].set_visible(False)
f.supxlabel('RankC (%)',fontsize=8,x=.5,y=-.03)
h,lb=axs[0][0].get_legend_handles_labels(); f.legend(h,lb,loc='upper center',bbox_to_anchor=(.42,1.06),ncol=2,frameon=False,fontsize=7,handletextpad=.2,columnspacing=1)
f.savefig(R/'report/fig_pairs.pdf',bbox_inches='tight',pad_inches=.02); f.savefig(R/'report/fig_pairs.png',dpi=220,bbox_inches='tight',pad_inches=.02)
