import pandas as pd, sys
d='phase1/results_run3/'
a=pd.read_csv(d+'attack_summary.csv'); s=pd.read_csv(d+'explanation_similarity.csv'); e=pd.read_csv(d+'expensive_similarity.csv')
M=['densenet121','resnet50','efficientnet_b0','vit_b_16','vgg16']
short={'densenet121':'DenseNet','resnet50':'ResNet','efficientnet_b0':'EffNet','vit_b_16':'ViT','vgg16':'VGG'}
main=['noise_8','fgsm_8','bim_8','pgd_8','jsma','latent_8','aa_8','aa_4','patch_5','patch_10','expl_8']
out=[]
def md(df,fmt='{:.2f}'):
    df=df.copy(); df.columns=[short.get(c,c) for c in df.columns]
    cols=list(df.columns); L=['| attack | '+' | '.join(cols)+' |','|'+'---|'*(len(cols)+1)]
    for i,r in df.iterrows(): L.append('| '+str(i)+' | '+' | '.join('–' if pd.isna(v) else fmt.format(v) for v in r)+' |')
    return '\n'.join(L)
def piv(df,val,ds,atts,**flt):
    x=df[df.dataset==ds]
    for k,v in flt.items(): x=x[x[k]==v]
    p=x.pivot_table(index='attack',columns='model',values=val); return p.reindex(index=[t for t in atts if t in p.index],columns=[m for m in M if m in p.columns])
out.append('# Phase 1 results (run 3, Modal): 5 models × 2 datasets × 27 attack settings\n')
out.append('Images: 100 per dataset (same 100 images for every attack/model pair, correctly classified by all 5 models). LIME/SHAP: 20 (ImageNet) / 10 (CIFAR-10) images. Similarity = clean-vs-attacked explanation; **1 = unchanged, lower = more distorted**. `orig` = explaining the original class; `adv` = explaining the class predicted on the attacked image. Raw shards: Hugging Face `arulkumarann/adversarial-xai-data/phase1_run3` (2,980 files). Full CSVs next to this file.\n')
for ds,name in [('imagenet','ImageNet'),('cifar10','CIFAR-10')]:
    out.append(f'## {name}\n')
    out.append('### Attack success rate (label flipped)\n'); out.append(md(piv(a,'success_rate',ds,main))+'\n')
    out.append('### Mean L2 / L∞ of perturbation (ResNet column, for scale)\n')
    x=a[(a.dataset==ds)&(a.model=='resnet50')].set_index('attack').reindex(main)[['linf','l2','l0_frac']]
    out.append('| attack | L∞ | L2 | L0 frac |\n|---|---|---|---|\n'+'\n'.join(f'| {i} | {r.linf:.4f} | {r.l2:.2f} | {r.l0_frac:.3f} |' for i,r in x.iterrows())+'\n')
    for meth,title in [('gradcam','Grad-CAM (last conv), target = original class'),('gradcam','Grad-CAM, target = adversarial class'),('gradcam_mid','Grad-CAM mid-layer, original class'),('ig','Integrated Gradients, original class'),('saliency','Saliency (|grad|), original class'),('lrp','LRP (ResNet/VGG only), original class')]:
        tg='adv' if 'adversarial' in title else 'orig'
        for val,vn in [('ssim','SSIM'),('spearman','Spearman'),('iou_top20','IoU top-20%')]:
            if val!='ssim' and meth!='gradcam': continue
            if val!='ssim' and tg=='adv': continue
            p=piv(s,val,ds,main,method=meth,target=tg)
            if p.empty: continue
            out.append(f'### {title} — {vn}\n'); out.append(md(p)+'\n')
    out.append('### Grad-CAM SSIM vs ε (original class)\n')
    for fam in ['fgsm','bim','pgd','latent']:
        atts=[f'{fam}_{k}' for k in [1,2,4,8,16]]
        out.append(f'**{fam}**\n'); out.append(md(piv(s,'ssim',ds,atts,method='gradcam',target='orig'))+'\n')
    out.append('### Success rate vs ε\n')
    for fam in ['fgsm','bim','pgd','latent']:
        atts=[f'{fam}_{k}' for k in [1,2,4,8,16]]
        out.append(f'**{fam}**\n'); out.append(md(piv(a,'success_rate',ds,atts))+'\n')
    out.append('### LIME / SHAP (SSIM, original class)\n')
    ea=['noise_8','fgsm_8','bim_8','pgd_8','jsma','latent_8','aa_8','aa_4','patch_5','patch_10','expl_8']
    for meth in ['lime','lime_fixed','shap']:
        out.append(f'**{meth}**\n'); out.append(md(piv(e,'ssim',ds,ea,method=meth,target='orig'))+'\n')
    f=e[(e.dataset==ds)&(e.attack=='lime_floor')].set_index('model').reindex(M)
    out.append('**LIME self-similarity floor (re-run of LIME on the same clean image, SSIM)**: '+', '.join(f'{short[m]} {f.loc[m,"ssim"]:.2f}' for m in M if m in f.index and pd.notna(f.loc[m,"ssim"]))+'\n')
open('phase1/results_run3/RESULTS.md','w').write('\n'.join(out))
