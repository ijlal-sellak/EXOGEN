import {useEffect,useState} from 'react';
import {Archive, Download, FileJson, Scale} from 'lucide-react';
import {api,artifact,fixed,message,title,type ArchiveEntry,type Summary} from './api';
import {Empty, Loading} from './ui';

export default function ResearchArchive({open}: {open:(id:string)=>void}) {
  const [rows,setRows] = useState<Summary[]|null>(null);
  const [query,setQuery] = useState('');
  const [provider,setProvider] = useState('');
  const [assessment,setAssessment] = useState('');
  const [selected,setSelected] = useState<string[]>([]);
  const [comparison,setComparison] = useState<ArchiveEntry[]>([]);
  const [inspect,setInspect] = useState<ArchiveEntry|null>(null);
  const [error,setError] = useState('');
  useEffect(()=>{
    const controller = new AbortController();
    api<Summary[]>('/sessions',{signal:controller.signal}).then(setRows)
      .catch(err=>{if(!controller.signal.aborted)setError(message(err));});
    return ()=>controller.abort();
  },[]);
  const matching=rows?.filter(row=>(row.target+' '+row.id+' '+(row.tic??'')).toLowerCase().includes(query.trim().toLowerCase())
    && (!provider||row.provider===provider) && (!assessment||row.assessment===assessment));
  async function compare() {
    setError('');setComparison([]);
    try {
      const values=await Promise.all(selected.map(id=>api<ArchiveEntry>('/sessions/'+id)));
      const [a,b]=values.map(item=>item.summary);
      if (!a?.tic||a.tic!==b?.tic||!a.sector||a.sector!==b.sector) throw new Error('Compare two sessions with the same measured TIC and TESS sector.');
      setComparison(values);
    } catch(error) {setError(message(error));}
  }
  async function details(id:string) {
    try {setInspect(await api<ArchiveEntry>('/sessions/'+id));}
    catch(error) {setError(message(error));}
  }
  return <div className="detail-layout">
    <section className="panel">
      <div className="panel-title"><div className="title-group"><Archive size={16}/><h2>Saved research sessions</h2></div>
        <span className="micro">SQLITE CHECKPOINTS · PUBLISHED REPORTS</span></div>
      <div className="filter-row">
        <input className="filter-input" aria-label="Filter archived investigations" placeholder="Search target, TIC or session" value={query} onChange={e=>setQuery(e.target.value)}/>
        <select className="filter-input" aria-label="Filter by provider" value={provider} onChange={e=>setProvider(e.target.value)}>
          <option value="">All providers</option>{[...new Set(rows?.map(row=>row.provider))].map(value=><option value={value} key={value}>{title(value)}</option>)}</select>
        <select className="filter-input" aria-label="Filter by assessment" value={assessment} onChange={e=>setAssessment(e.target.value)}>
          <option value="">All assessments</option>{[...new Set(rows?.map(row=>row.assessment).filter(Boolean))].map(value=><option key={value} value={value}>{title(value)}</option>)}</select>
        <button className="secondary" disabled={selected.length!==2} onClick={()=>void compare()}><Scale size={14}/> Compare selected</button>
      </div>
      {error && <p className="chart-info warning" role="alert">{error}</p>}
      {!rows && !error ? <Loading/> : matching?.length ? <div className="table-wrap"><table className="data-table">
        <thead><tr><th>Select</th><th>Target / session</th><th>Report date</th><th>Provider</th><th>Assessment</th><th>Runtime</th><th>Calls</th><th>Status</th><th>Actions</th></tr></thead><tbody>
        {matching.map(row=><tr key={row.id}><td><input type="checkbox" aria-label={'Compare '+row.id}
          checked={selected.includes(row.id)} disabled={selected.length===2&&!selected.includes(row.id)}
          onChange={e=>{setComparison([]);setSelected(e.target.checked?[...selected,row.id]:selected.filter(id=>id!==row.id));}}/></td>
          <td>{row.target}<small>{row.id}</small></td><td>{new Date(row.created_at).toLocaleDateString()}</td>
          <td>{title(row.provider)}</td><td>{title(row.assessment)}</td><td>{fixed(row.runtime,1)} s</td>
          <td>{row.tool_calls}</td><td>{title(row.status)}</td><td><div className="button-row">
            <button className="text-button" onClick={()=>open(row.id)}>Open</button>
            <button className="text-button" onClick={()=>void details(row.id)}>Artifacts</button>
          </div></td></tr>)}</tbody></table></div> : <Empty text="No matching archived investigations."/>}
    </section>
    {!!comparison.length && <section className="panel"><div className="panel-title"><h2>Compatible session comparison</h2></div>
      <div className="ml-grid">{comparison.map(row=><div key={row.summary.id}>{row.summary.id} · {title(row.summary.provider)}
        <b>{row.report.detection ? fixed(row.report.detection.period_days,7)+' d' : 'Unavailable'}</b>
        <p>{title(row.summary.assessment)} · {row.summary.tool_calls} tools · {fixed(row.summary.runtime,1)} s</p>
      </div>)}</div></section>}
    {inspect && <section className="panel">
      <div className="panel-title"><h2>{inspect.summary.target} · {inspect.summary.id}</h2>
        <button className="text-button" onClick={()=>setInspect(null)}>Close</button></div>
      <div className="section-pad"><div className="button-row">{inspect.artifacts.filter(name=>name.endsWith('.png')||['research_report.md','research_report.json','evidence_ledger.json'].includes(name)).map(name=>
        <a className="secondary" href={artifact(inspect.summary.id,name)+'?download=true'} key={name}><Download size={13}/>{name}</a>)}</div>
        <details><summary><FileJson size={14} style={{display:'inline'}}/> Inspect evidence ledger</summary>
          <pre>{JSON.stringify(inspect.report.blind_evidence,null,2)}</pre>{inspect.artifacts.includes('evidence_ledger.json')&&
            <a className="text-button" href={artifact(inspect.summary.id,'evidence_ledger.json')} target="_blank" rel="noreferrer">Open complete ledger</a>}
        </details></div>
    </section>}
  </div>;
}
