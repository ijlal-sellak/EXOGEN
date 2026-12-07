import {useEffect, useRef, useState} from 'react';
import {Download, FlaskConical, Maximize, RotateCcw} from 'lucide-react';
import Plotly from 'plotly.js-dist-min';
import {api, artifact, fixed, type ArchiveEntry} from './api';
import {Empty, Loading} from './ui';

const charts = [
  ['raw', 'Raw photometry','photometry-01_raw_light_curve.png'],
  ['cleaned','Cleaned photometry','photometry-02_normalized_light_curve.png'],
  ['detrended','Detrended photometry','photometry-03_detrended_light_curve.png'],
  ['periodogram','BLS periodogram','detection-01_bls_periodogram.png'],
  ['folded','Phase-folded transit','detection-03_phase_folded_light_curve.png'],
  ['model','Transit model','detection-04_binned_transit_model.png'],
  ['odd_even','Odd/even depths','verification-01_odd_even_transits.png'],
  ['secondary_eclipse','Secondary eclipse','verification-02_secondary_eclipse_search.png'],
  ['stellar_variability','Stellar variability','verification-06_stellar_variability_periodogram.png'],
  ['noise_analysis','Correlated noise','verification-08_noise_diagnostics.png'],
  ['harmonics','Harmonic analysis','verification-07_harmonic_comparison.png'],
  ['robustness','Robustness','verification-09_robustness_analysis.png'],
] as const;
type Kind = typeof charts[number][0];
interface Plot {
  x: number[]; y: number[]; error?: number[]; model_x?: number[]; model_y?: number[];
  x_label: string; y_label: string; provenance: string; period_interval?: [number,number]; labels?: string[];
}

function measurementPlot(kind: Kind, value: {measurements: Record<string, unknown>}): Plot | null {
  const measurements = value.measurements;
  if (kind === 'stellar_variability') {
    const x = measurements.frequency_per_day;
    const y = measurements.power;
    if (Array.isArray(x) && Array.isArray(y) && x.length === y.length) return {
      x,y,x_label:'Frequency (cycles/day)',y_label:'Lomb–Scargle power',provenance:'EXOGEN stellar_variability artifact'};
  }
  if (kind === 'noise_analysis' && Array.isArray(measurements.time_binned)) {
    const rows = measurements.time_binned.filter(r => typeof r.hours === 'number' && typeof r.beta === 'number');
    if (rows.length) return {x:rows.map(r=>r.hours),y:rows.map(r=>r.beta),x_label:'Bin duration (h)',
      y_label:'Time-averaging beta',provenance:'EXOGEN noise_analysis artifact'};
  }
  if (kind === 'odd_even' && Array.isArray(measurements.trials)) {
    const row = measurements.trials[0];
    if (row && typeof row.odd_depth === 'number' && typeof row.even_depth === 'number') return {
      x:[1,2],y:[row.odd_depth*1e6,row.even_depth*1e6],error:[row.odd_error*1e6,row.even_error*1e6],
      x_label:'Transit parity', y_label:'Depth (ppm)',provenance:'EXOGEN odd_even primary trial'};
  }
  if (kind === 'secondary_eclipse') {
    const rows = [measurements.targeted, measurements.exploratory].filter(
      (row): row is {phase:number;depth:number;error:number} => !!row && typeof row === 'object'
      && 'phase' in row && 'depth' in row && 'error' in row
      && typeof row.phase === 'number' && typeof row.depth === 'number' && typeof row.error === 'number');
    if (rows.length) return {
      x:rows.map(row=>row.phase), y:rows.map(row=>row.depth*1e6), error:rows.map(row=>row.error*1e6),
      x_label:'Orbital phase',y_label:'Trial depth (ppm)',provenance:'EXOGEN targeted and exploratory secondary-eclipse peaks'};
  }
  if (kind === 'harmonics' && Array.isArray(measurements.ranking)) {
    const rows=measurements.ranking.filter(row=>typeof row.period_days==='number' && typeof row.bls_power==='number');
    if (rows.length) return {x:rows.map(row=>row.period_days), y:rows.map(row=>row.bls_power),
      x_label:'Trial period (d)',y_label:'BLS power',provenance:'EXOGEN ranked primary and alternative periods'};
  }
  if (kind === 'robustness' && Array.isArray(measurements.cases)) {
    const rows=measurements.cases.filter(row=>typeof row.period_fraction_change==='number' && typeof row.case==='string');
    if (rows.length) return {x:rows.map((_row,i)=>i+1), y:rows.map(row=>100*row.period_fraction_change),
      labels:rows.map(row=>row.case),x_label:'Perturbation index',y_label:'Period change (%)',
      provenance:'EXOGEN detrending, duration and event-subset perturbations'};
  }
  return null;
}

export default function Laboratory({entry, showErrors}: {entry: ArchiveEntry | null; showErrors: boolean}) {
  const [kind,setKind] = useState<Kind>('folded');
  const [data,setData] = useState<Plot | null>(null);
  const [pending,setPending] = useState(false);
  const [error,setError] = useState('');
  const [provenance,setProvenance] = useState<Record<string, unknown> | null>(null);
  const graph = useRef<HTMLDivElement>(null);
  const area = useRef<HTMLDivElement>(null);
  const id = entry?.summary.id;
  const definition = charts.find(row=>row[0]===kind)!;
  const figure = entry?.artifacts.includes(definition[2]) ? definition[2] : undefined;
  const jsonArtifact = entry?.artifacts.includes(kind + '.json') ? kind + '.json' : undefined;

  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    async function load() {
      setPending(true); setData(null); setProvenance(null); setError('');
      try {
        if (jsonArtifact) {
          const response = await fetch(artifact(id!,jsonArtifact), {signal:controller.signal});
          if (!response.ok) throw new Error('Verification artifact is unavailable.');
          const json = await response.json() as {measurements: Record<string, unknown>};
          if (!controller.signal.aborted) {setProvenance(json); setData(measurementPlot(kind,json));}
        } else if (['raw','cleaned','detrended','folded','model','periodogram'].includes(kind)) {
          const result = await api<Plot>('/sessions/' + id + '/charts/' + kind, {signal:controller.signal});
          if (!controller.signal.aborted) setData(result);
        }
      } catch {
        if (!controller.signal.aborted && !figure) setError('Interactive measurements are unavailable for this artifact.');
      } finally {if (!controller.signal.aborted) setPending(false);}
    }
    void load();
    return () => controller.abort();
  }, [kind, id, jsonArtifact, figure]);

  useEffect(() => {
    const node = graph.current;
    if (!node || !data) return;
    const lines = kind === 'periodogram' || kind === 'stellar_variability';
    const points = {type:'scattergl',mode:lines?'lines':'markers',x:data.x,y:data.y,text:data.labels,
      line:{color:'#66caff',width:1}, marker:{color:'#66caff',size:data.x.length < 50 ? 9 : 3,opacity:.65}, name:'Measured',
      error_y:showErrors && data.error ? {array:data.error, color:'#78a7c7',thickness:.5,width:0} : undefined};
    const traces: object[] = [points];
    if (data.model_x) traces.push({type:'scatter',mode:'lines',name:'Fitted BLS box',x:data.model_x,y:data.model_y,
      line:{color:'#f3bd72',width:2}});
    const axis = {gridcolor:'#223149',zerolinecolor:'#334864',tickfont:{color:'#b5c4d8'},automargin:true};
    void Plotly.react(node,traces,{paper_bgcolor:'#0d1421',plot_bgcolor:'#0a1120',font:{color:'#dce8f7',size:11},
      xaxis:{...axis,title:{text:data.x_label},...(kind==='odd_even' ? {tickvals:[1,2],ticktext:['Odd','Even']} : {})},
      yaxis:{...axis,title:{text:data.y_label}},margin:{l:70,r:26,b:52,t:25},showlegend:!!data.model_x,dragmode:'pan'},
      {responsive:true,displaylogo:false,scrollZoom:true}).catch(() => setError('Plotly could not render this dataset.'));
    const size = new ResizeObserver(() => Plotly.Plots.resize(node));
    size.observe(node);
    return () => {size.disconnect(); Plotly.purge(node);};
  }, [data,kind,showErrors]);

  if (!entry || !id) return <section className="panel"><Empty text="Open an archived session or finish a live investigation to inspect scientific products."/></section>;
  function csv() {
    if (!data) return;
    const rows = ['"' + data.x_label + '","' + data.y_label + '","Measurement error","Sample"',
      ...data.x.map((x,index)=>[x,data.y[index],data.error?.[index]??'',
        '"' + (data.labels?.[index]??'').replaceAll('"','""') + '"'].join(','))];
    const url = URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv'}));
    const link = document.createElement('a');link.href=url;link.download=kind+'-exogen.csv';link.click();
    window.setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  return <section className="panel">
    <div className="panel-title"><div className="title-group"><FlaskConical size={16}/><h2>{entry.report.target} · Scientific products</h2></div>
      <span className="micro">{id}</span></div>
    <div className="tab-list">{charts.map(([key,name])=><button key={key} onClick={()=>setKind(key)} aria-pressed={key===kind}>{name}</button>)}</div>
    <div className="chart-area" ref={area}>
      <div className="chart-toolbar"><b>{definition[1]}</b>
        <button className="secondary" disabled={!data} onClick={()=>graph.current && void Plotly.relayout(graph.current,
          {'xaxis.autorange':true,'yaxis.autorange':true})}><RotateCcw size={13}/> Reset axes</button>
        <button className="secondary" onClick={()=>void (document.fullscreenElement ? document.exitFullscreen() :
          area.current?.requestFullscreen())?.catch(()=>setError('Fullscreen is unavailable.'))}><Maximize size={13}/> Fullscreen</button>
        {data ? <button className="secondary" onClick={()=>graph.current && void Plotly.downloadImage(graph.current,
          {format:'png',filename:'exogen-'+kind}).catch(()=>setError('PNG export is unavailable.'))}><Download size={13}/> PNG</button>
          : figure && <a className="secondary" href={artifact(id,figure)+'?download=true'}><Download size={13}/> PNG</a>}
        <button className="secondary" disabled={!data} onClick={csv}><Download size={13}/> CSV</button>
      </div>
      {data ? <div ref={graph} className="chart-box" aria-label={definition[1]+' interactive plot'}/>
        : pending ? <Loading text="Loading scientific measurements"/> : figure
          ? <img className="chart-figure" src={artifact(id,figure)} alt={definition[1]+' — archived scientific figure'}/>
          : provenance ? <div className="section-pad"><p>Numerical investigation artifact</p><pre>{JSON.stringify(provenance,null,2)}</pre></div>
          : <Empty text={error || 'This session has no compatible scientific artifact for the selected view.'}/>}
    </div>
    {data && <p className="chart-info">{data.provenance}
      {data.period_interval && ' · BLS period interval (95%) '+fixed(data.period_interval[0],7)+'–'+fixed(data.period_interval[1],7)+' d'}</p>}
    {!data && figure && <p className="chart-info">Archived EXOGEN figure · WASP-18 sector 2 · Static scientific output</p>}
    {jsonArtifact && <p className="chart-info"><a className="text-button" href={artifact(id,jsonArtifact)+'?download=true'}>Download verification record</a></p>}
  </section>;
}
