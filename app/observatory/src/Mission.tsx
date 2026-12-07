import {Link} from 'react-router-dom';
import {Activity, ArrowUpRight, ChevronRight, CirclePause, FlaskConical, History, Play, Radio, RotateCcw, ScanLine, SlidersHorizontal, Target as TargetIcon, Waves} from 'lucide-react';
import {useState, type FormEvent, type ReactNode} from 'react';
import {fixed, jobLabel, numeric, terminal, title, type Activity as Event, type Config, type Health, type Job, type ObservationLookup, type Session, type Target} from './api';

function Group({title: heading, children, icon}: {title: string; children: ReactNode; icon: ReactNode}) {
  return <div className="status-group"><h3>{icon}{heading}</h3><dl>{children}</dl></div>;
}
function Row({label, value, tone}: {label: string; value: ReactNode; tone?: string}) {
  return <div><dt>{label}</dt><dd className={tone || ''}>{value ?? 'Unavailable'}</dd></div>;
}
const withUnit = (value: unknown, precision: number, unit: string) =>
  typeof value === 'number' ? fixed(value, precision) + ' ' + unit : 'Unavailable';

export function ScientificStatus({health, target, session, job, archived, activity}: {
  health: Health | null; target: Target; session: Session | null; job: Job | null; archived: boolean; activity: Event[];
}) {
  const photo = session?.blind_evidence.find(row => row.tool === 'preprocess_observations')?.measurements;
  const source = session?.blind_evidence.find(row => row.tool === 'acquire_observations')?.measurements.source;
  const detection = session?.detection;
  const lastProvider = activity.findLast(event => event.event === 'provider' && event.mode === 'gemini');
  const providerStatus = !archived && lastProvider
    ? lastProvider.fallback === true ? 'Fallback · ' + title(typeof lastProvider.reason === 'string' ? lastProvider.reason : undefined) :
      typeof lastProvider.outcome === 'string' ? title(lastProvider.outcome) : 'Provider unavailable'
    : 'Configured';
  const targetMatches = session?.tic_id && target.tic ? session.tic_id === target.tic :
    session?.target.toLowerCase() === target.name.toLowerCase();
  const scopedSession = targetMatches ? session : null;
  const displayPhoto = scopedSession ? photo : undefined;
  const displayDetection = scopedSession ? detection : undefined;
  return <aside className="panel science-panel" aria-label="Scientific status">
    <div className="panel-title"><div className="title-group"><Activity size={16}/><h2>Scientific status</h2></div>
      <span className="micro">{archived ? 'ARCHIVE' : 'LIVE'}</span></div>
    <Group title="System" icon={<Radio size={13}/>}>
      <Row label="Backend" value={health ? <><i className="dot green"/> Online</> : 'Unavailable'} tone={health ? 'positive' : ''}/>
      <Row label="Gemini" value={health?.gemini === 'configured'
        ? providerStatus
        : health ? 'Unconfigured' : 'Unavailable'} />
      <Row label="Session" value={archived ? scopedSession ? 'Archived' : 'Unavailable' : jobLabel(job)}/>
      <Row label="Scientific engine" value={health ? title(health.engine) : 'Unavailable'}/>
    </Group>
    <Group title="Astronomical target" icon={<TargetIcon size={13}/>}>
      <Row label="Target" value={target.name}/><Row label="TIC" value={target.tic}/>
      <Row label="Right ascension" value={withUnit(target.ra, 5, '°')}/>
      <Row label="Declination" value={withUnit(target.dec, 5, '°')}/>
      <Row label="TESS sector" value={scopedSession?.sector}/>
      <Row label="Data source" value={typeof source === 'string' && scopedSession ? 'TESS / MAST' : 'Unavailable'}/>
    </Group>
    <Group title="Photometry" icon={<Waves size={13}/>}>
      <Row label="Observations" value={typeof displayPhoto?.valid_count === 'number' && typeof displayPhoto?.removed_count === 'number'
        ? numeric(displayPhoto.valid_count + displayPhoto.removed_count) : 'Unavailable'}/>
      <Row label="Retained" value={numeric(displayPhoto?.valid_count)}/>
      <Row label="Baseline" value={withUnit(displayPhoto?.duration_days, 2, 'd')}/>
      <Row label="Data quality" value={displayPhoto ? 'Quality filtered' : 'Unavailable'}/>
    </Group>
    <Group title="Detection" icon={<ScanLine size={13}/>}>
      <Row label="Orbital period" value={withUnit(displayDetection?.period_days, 6, 'd')} tone={displayDetection ? 'scientific' : ''}/>
      <Row label="Transit depth" value={withUnit(displayDetection?.depth_ppm, 1, 'ppm')}/>
      <Row label="Transit duration" value={withUnit(displayDetection?.duration_hours, 2, 'h')}/>
      <Row label="Formal SNR" value={fixed(displayDetection?.depth_snr, 1)}/>
      <Row label="Observed events" value={displayDetection?.observed_events}/>
    </Group>
    <Group title="AI Scientist" icon={<FlaskConical size={13}/>}>
      <Row label="Current tool" value={archived && scopedSession ? 'Session ended' : terminal(job) && !archived
        ? 'No active tool' : scopedSession?.current_action?.tool ? title(scopedSession.current_action.tool) : 'Unavailable'}/>
      <Row label="LLM / tools" value={scopedSession ? scopedSession.llm_calls + ' / ' + scopedSession.tool_calls : 'Unavailable'}/>
      <Row label="Runtime" value={withUnit(scopedSession?.elapsed_seconds, 1, 's')}/>
      <Row label="Assessment" value={title(scopedSession?.blind_assessment)} tone={scopedSession?.blind_assessment ? 'scientific' : ''}/>
    </Group>
  </aside>;
}

export function ResearchControls({config, setConfig, job, launch, cancel, resume, reset, busy, lookup, retryLookup}: {
  config: Config; setConfig: (value: Config) => void; job: Job | null; launch: (event: FormEvent) => void;
  cancel: () => void; resume: () => void; reset: () => void; busy: boolean;
  lookup: ObservationLookup | null; retryLookup: () => void;
}) {
  const change = <T extends keyof Config>(key: T, value: Config[T]) => setConfig({...config, [key]:value});
  const active = !!job && !terminal(job);
  const available = lookup?.state === 'ready' ? lookup.data : null;
  const canLaunch = available?.status === 'available' &&
    (config.sector === null || available.compatible_sectors.includes(config.sector));
  const canReuse = available?.target.tic === 100100827 && (config.sector ?? available.automatic_sector) === 2;
  return <section id="research-controls" className="panel research-controls">
    <div className="panel-title"><div className="title-group"><SlidersHorizontal size={17}/><h2>Research control</h2></div>
      <span className="micro">EXOGEN SCIENTIFIC ENGINE</span></div>
    <form className="research-form" onSubmit={launch}>
      <div className="form-fields">
        <label>Target name / TIC<input value={config.target} onChange={e => setConfig({...config, target:e.target.value,
          sector:null,reuse_demo_photometry:false})} required maxLength={80} placeholder="WASP-18"/></label>
        <label>TESS sector<select value={config.sector ?? ''} aria-describedby="observation-status"
          onChange={e => setConfig({...config, sector:e.target.value ? Number(e.target.value) : null,
            reuse_demo_photometry:config.reuse_demo_photometry && Number(e.target.value || available?.automatic_sector) === 2})}>
          <option value="">Automatic selection (recommended)</option>
          {available?.compatible_sectors.map(sector=><option key={sector} value={sector}>Sector {sector}</option>)}
        </select></label>
        <label>Agent provider<select value={config.provider} onChange={e => change('provider', e.target.value)}>
          <option value="deterministic">Deterministic policy</option><option value="gemini">Gemini</option></select></label>
        <label className="objective">Research objective<textarea rows={2} maxLength={1200} value={config.objective}
          required onChange={e => change('objective',e.target.value)}/></label>
      </div>
      <div className="observation-status" id="observation-status" aria-live="polite">
        {!config.target.trim() ? <p>Enter a target name or TIC identifier.</p> :
          lookup?.state === 'error' ? <p className="warning">{lookup.error} <button className="text-button" type="button" onClick={retryLookup}>Retry lookup</button></p> :
          !available ? <p>Resolving target and checking MAST observations…</p> : <>
            <p><strong>Resolved · {available.target.name}</strong> · {available.target.tic ? 'TIC ' + available.target.tic : 'TIC unavailable'}</p>
            <p>TESS sectors reported by MAST · {available.sectors.join(', ') || 'None'}</p>
            {available.status === 'available' ? <details>
              <summary>{available.products.length} compatible {available.products.length === 1 ? 'product' : 'products'}
                {available.automatic_sector !== null && ' · Automatic choice: sector ' + available.automatic_sector}</summary>
              <ul>{available.products.map(p=><li key={p.filename}>Sector {p.sector} · {p.author} · {p.cadence_seconds} s · {p.filename}</li>)}</ul>
            </details> : <p className="warning">{available.status === 'no_tess_observations' ?
              'No TESS observations reported by MAST.' : 'No compatible SPOC or TESS-SPOC light curve available.'}</p>}
          </>}
      </div>
      <details className="advanced"><summary><ChevronRight size={14}/> Advanced settings</summary>
        <div className="form-fields">
          <label>Max runtime (s)<input type="number" min={15} max={600} required value={config.max_runtime}
            onChange={e => change('max_runtime', Number(e.target.value))}/></label>
          <label>Max tool calls<input type="number" min={1} max={30} required value={config.max_tool_calls}
            onChange={e => change('max_tool_calls', Number(e.target.value))}/></label>
          <label>Max iterations<input type="number" min={1} max={40} required value={config.max_iterations}
            onChange={e => change('max_iterations', Number(e.target.value))}/></label>
          <label className="check"><input checked={config.reference} type="checkbox"
            onChange={e => change('reference',e.target.checked)}/> Compare published reference after blind freeze</label>
          <label className="check"><input type="checkbox" checked={config.reuse_demo_photometry}
            disabled={!canReuse}
            onChange={e => change('reuse_demo_photometry',e.target.checked)}/> Use cached WASP-18 sector 2 photometry</label>
        </div>
      </details>
      <div className="button-row">
        <button className="primary" disabled={busy || active || !canLaunch} type="submit"><Play size={15} fill="currentColor"/> Launch investigation</button>
        <button className="secondary" type="button" disabled={busy || !active || job?.status === 'cancelling'}
          onClick={cancel}><CirclePause size={15}/> Cancel</button>
        {job?.can_resume && <button className="secondary" type="button" disabled={busy} onClick={resume}><Play size={14}/> Resume</button>}
        <Link to="/archive" className="secondary"><History size={15}/> Load archived research</Link>
        <button className="icon-button" type="button" aria-label="Reset configuration" title="Reset configuration" onClick={reset}><RotateCcw size={15}/></button>
      </div>
    </form>
  </section>;
}

export function ActivityList({events, archived, compact = false}: {events: Event[]; archived: boolean; compact?: boolean}) {
  const [selection, setSelection] = useState<Event | null>(null);
  const rows = compact ? events.slice(-5).reverse() : events.slice().reverse();
  return <section className="panel activity-panel">
    <div className="panel-title"><div className="title-group"><Activity size={16}/><h2>Investigation activity</h2></div>
      {compact ? <Link className="text-button" to="/scientist">View workflow <ArrowUpRight size={13}/></Link>
      : <span className="micro">{archived ? 'RECORDED EVENTS' : 'LIVE CHECKPOINTS'}</span>}</div>
    {rows.length ? <ol className="events">{rows.map((row, index) =>
      <li key={index}><button type="button" className="event" onClick={() => setSelection(row)}>
        <span className="time">{fixed(row.elapsed_seconds,1)}s</span>
        <i className={'dot ' + (row.outcome === 'rejected' ? 'amber' : 'blue')}/>
        <span>{title(row.event)}{row.tool ? ' · ' + title(row.tool) : ''}</span>
        <span className="event-origin">{row.evidence_id || title(row.mode)}</span>
      </button></li>)}</ol> : <div className="empty">No investigation events are available.</div>}
    {selection && <div className="record-detail"><div><b>Recorded event</b>
      <button className="text-button" onClick={() => setSelection(null)}>Close</button></div>
      <pre>{JSON.stringify(selection,null,2)}</pre></div>}
  </section>;
}
