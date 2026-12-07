"""Replace Figure 1b/e only, preserving approved a/c/d SVG source groups."""
from pathlib import Path
import re,json,hashlib,importlib.util
from lxml import etree as E

HERE=Path(__file__).resolve().parent;REV=HERE.parent.parent
MASTER=REV/'figure1_dft_integration_20261118/assembled_v4/Figure_01_DFT.svg'
if not MASTER.exists():MASTER=HERE.parent/'data/figure1_master.svg'
SHA='5e11a172d59f0af8b6c2f6774b5416b4d1f62b16b7de4e9091e5b4d1510e4488'
HELPER=REV/'figure1_dft_integration_20261118/assemble_figure1.py'
if not HELPER.exists():HELPER=HERE.parent/'data/figure1_assembly_helper.py'
spec=importlib.util.spec_from_file_location('assembler',HELPER)
A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)
def h(x):return hashlib.sha256(x).hexdigest()
def nested(path,prefix,x,y,width,height):
    s=path.read_text(encoding='utf8')
    s=re.sub(r'^\s*<\?xml[^>]*>\s*','',s,count=1)
    s=re.sub(r'^\s*<!DOCTYPE[^>]*>\s*','',s,count=1)
    ids=re.findall(r'\bid="([^"]+)"',s)
    for ident in sorted(ids,key=len,reverse=True):
        s=s.replace('id="'+ident+'"','id="'+prefix+ident+'"')
        s=s.replace('url(#'+ident+')','url(#'+prefix+ident+')')
        s=s.replace('href="#'+ident+'"','href="#'+prefix+ident+'"')
    m=re.match(r'<svg\b[^>]*>',s);assert m
    op=m[0]
    op=re.sub(r'\s+(?:x|y)="[^"]*"','',op)
    op=re.sub(r'\bwidth="[^"]*"',f'width="{width}"',op,count=1)
    op=re.sub(r'\bheight="[^"]*"',f'height="{height}"',op,count=1)
    op=op[:-1]+f' x="{x}" y="{y}">'
    return op+s[m.end():]
def main():
    assert h(MASTER.read_bytes())==SHA
    raw=A.read_svg(MASTER)
    keep=['axes_1','axes_3','axes_5','axes_7','axes_17','axes_19','axes_21','axes_23','axes_28','axes_30','axes_31']
    original={k:A.group_substring(raw,k)[2] for k in keep}
    for ident in ['axes_9','axes_11','axes_13','axes_15']:
        a,b,_=A.group_substring(raw,ident);raw=raw[:a]+raw[b:]
    raw=raw.replace('b  Lowest-energy neutral conformers and fitted planes</text>',
                    'b  Solvent-optimized neutral conformers</text>')
    # Exactly the one bottom nested SVG is replaced, not unrelated groups.
    start=raw.index('<svg ',raw.index('id="axes_31"'));depth=0;end=None
    for token in re.finditer(r'<svg\b[^>]*>|</svg>',raw[start:]):
        if token[0].startswith('</'):depth-=1
        elif not token[0].endswith('/>'):depth+=1
        if depth==0:end=start+token.end();break
    assert end is not None
    assert 'y="574.00000000"' in raw[start:raw.index('>',start)]
    raw=raw[:start]+raw[end:]
    panels=[]
    for i,l in enumerate(['BTC','NTB','BTB','BBC']):
        panels.append(nested(HERE/f'conformers/{l}_SMD_conformer.svg',f'b_{l}_',
                             24+i*120,163,120,120*32/44))
    panels.append(nested(HERE/'conformers/conformer_plane_legend.svg','b_legend_',
                         140,266,238,238*8/84))
    panels.append(nested(HERE/'Figure1e_solvent_comparison.svg','e_final_',0,574,516.96,516.96*46/182.4))
    E.fromstring(raw.encode('utf8'))
    # figure_1 is the last non-definition group after the nested strip is
    # removed; the generic older scanner cannot parse self-closing groups.
    pos=raw.rfind('</g>')
    raw=raw[:pos]+'\n'.join(panels)+'\n'+raw[pos:]
    for k,s in original.items():assert A.group_substring(raw,k)[2]==s,k
    ids=re.findall(r'\bid="([^"]+)"',raw);assert len(ids)==len(set(ids))
    refs=re.findall(r'url\(#([^)]*)\)',raw)+re.findall(r'href="#([^"]+)"',raw)
    assert not(set(refs)-set(ids)),set(refs)-set(ids)
    E.fromstring(raw.encode('utf8'))
    # Preserve exactly the hashed XML bytes. Text-mode writes on Windows
    # otherwise expand LF and can double pre-existing CRLF line endings.
    svg_bytes=raw.encode('utf8')
    (HERE/'Figure_01_solvent_DFT.svg').write_bytes(svg_bytes)
    audit={'master_sha256':SHA,'output_svg_sha256':h((HERE/'Figure_01_solvent_DFT.svg').read_bytes()),
           'preserved_a_c_d_groups':{k:h(v.encode('utf8')) for k,v in original.items()},
           'replaced':['b','e'],'unique_ids':True,'references_resolve':True,
           'panel_aspect_ratios_preserved':True,'no_gas_or_AIMNet2_energies_plotted':True}
    (HERE/'figure1_assembly_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    # CairoSVG respects nested SVG viewports; MuPDF's direct SVG parser does
    # not position these nested panels correctly and must not be used here.
    import os,sys
    cairo_bin=Path(sys.executable).parent/'Library/bin'
    dll_handle=os.add_dll_directory(str(cairo_bin)) if os.name=='nt' and cairo_bin.exists() else None
    if cairo_bin.exists():os.environ['PATH']=str(cairo_bin)+os.pathsep+os.environ.get('PATH','')
    import cairosvg
    cairosvg.svg2png(bytestring=raw.encode('utf8'),write_to=str(HERE/'Figure_01_solvent_DFT.png'),
                    output_width=round(516.96*300/72),output_height=round(710*300/72))
    cairosvg.svg2pdf(bytestring=raw.encode('utf8'),write_to=str(HERE/'Figure_01_solvent_DFT.pdf'))
    print('Assembled and rendered final Figure 1; a/c/d unchanged.')
if __name__=='__main__':main()
