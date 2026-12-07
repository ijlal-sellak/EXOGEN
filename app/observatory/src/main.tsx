import {lazy, Suspense, useEffect, useRef, useState, type FormEvent} from 'react';
import {createRoot} from 'react-dom/client';
import {BrowserRouter, Link, NavLink, Route, Routes, useLocation, useNavigate} from 'react-router-dom';
import {MotionConfig, motion} from 'framer-motion';
import {Activity, Archive, ArrowUpRight, Bell, BrainCircuit, ChevronRight, CircleHelp, Command, FlaskConical, Globe2, LayoutDashboard, Maximize, Menu, Microscope, Orbit, Radio, Search, Settings2, X} from 'lucide-react';
import {api, defaultConfig, defaultTarget, fixed, jobLabel, message, post, terminal, type Activity as Event, type ArchiveEntry, type Config, type Health, type Job, type JobEvent, type ObservationLookup, type Observations, type Session, type Target} from './api';
import {ActivityList, ResearchControls, ScientificStatus} from './Mission';
import {Empty, Loading, Logo, VisualizationBoundary} from './ui';
import './styles.css';

const SkyViewer = lazy(() => import('./SkyViewer'));
const Laboratory = lazy(() => import('./Laboratory'));
const Planetary = lazy(() => import('./Planetary'));
const Scientist = lazy(() => import('./Scientist'));
const MachineLearning = lazy(() => import('./MachineLearning'));
const ResearchArchive = lazy(() => import('./ResearchArchive'));
const NAV = [
  ['/', 'Mission Control', LayoutDashboard], ['/sky', 'Sky Explorer', Globe2], ['/missions','Research Missions',Radio],
  ['/laboratory', 'Scientific Laboratory', FlaskConical], ['/scientist','AI Scientist',BrainCircuit],
  ['/ml','Machine Learning',Microscope], ['/archive','Research Archive',Archive]
] as const;
const SYSTEM = [['/settings','System Settings',Settings2], ['/about','About EXOGEN',CircleHelp]] as const;

function App() {
  const navigate = useNavigate();
  const {pathname} = useLocation();
  const [health, setHealth] = useState<Health | null>(null);
  const [archive, setArchive] = useState<ArchiveEntry | null>(null);
  const [mode, setMode] = useState<'archived' | 'live'>('archived');
  const [target, setTarget] = useState<Target>(defaultTarget);
  const [query, setQuery] = useState('');
  const [config, setConfig] = useState<Config>(defaultConfig);
  const [lookup, setLookup] = useState<ObservationLookup | null>(null);
  const [lookupRetry, setLookupRetry] = useState(0);
  const selectedName = config.target.trim();
  const observationLookup = lookup?.query === selectedName ? lookup : null;
  const [busy, setBusy] = useState(false);
  const [searching, setSearching] = useState(false);
  const [notice, setNotice] = useState('');
  const [notifications, setNotifications] = useState(false);
  const [mobile, setMobile] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const [liveResult, setLiveResult] = useState<ArchiveEntry | null>(null);
  const [live, setLive] = useState<Session | null>(null);
  const [events, setEvents] = useState<Event[]>([]);
  const stream = useRef<EventSource | null>(null);
  const searchInput = useRef<HTMLInputElement>(null);
  const lastArchiveRequest = useRef(0);
  const [showUnits, setShowUnits] = useState(true);
  const activeSession = mode === 'archived' ? archive?.report ?? null : live;
  const activity = mode === 'archived' ? archive?.activity ?? [] : events;
  const entry = mode === 'archived' ? archive : liveResult;

  useEffect(() => {
    let stopped = false;
    async function refresh() {
      try {
        const info = await api<Health>('/health');
        if (!stopped) setHealth(info);
      } catch {if (!stopped) setHealth(null);}
    }
    void refresh();
    const timer = window.setInterval(refresh, 12000);
    return () => {stopped = true; window.clearInterval(timer); stream.current?.close();};
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    const demo = health?.demo;
    if (demo && lastArchiveRequest.current === 0) {
      api<ArchiveEntry>('/sessions/' + demo, {signal:controller.signal}).then(data => {
        if (lastArchiveRequest.current === 0) setArchive(data);
      }).catch(error => {if (!controller.signal.aborted) setNotice(message(error));});
    }
    return () => controller.abort();
  }, [health?.demo]);
  useEffect(() => {
    if (!selectedName) return;
    const abort = new AbortController();
    const timer = window.setTimeout(async () => {
      setLookup({query:selectedName,state:'loading'});
      try {
        const data = await api<Observations>('/targets/observations?query=' + encodeURIComponent(selectedName),
          {signal:abort.signal});
        if (abort.signal.aborted) return;
        setLookup({query:selectedName,state:'ready',data});
        setTarget(data.target);
      } catch (error) {
        if (!abort.signal.aborted) setLookup({query:selectedName,state:'error',error:message(error)});
      }
    }, 400);
    return () => {window.clearTimeout(timer);abort.abort();};
  }, [selectedName, lookupRetry]);
  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key === 'k') {
        event.preventDefault();
        searchInput.current?.focus();
      }
    }
    window.addEventListener('keydown',shortcut);
    return () => window.removeEventListener('keydown',shortcut);
  }, []);

  function useTarget(selected: Target) {
    setConfig({...defaultConfig,target:selected.name});
  }
  async function openArchive(id: string) {
    const request = ++lastArchiveRequest.current;
    setBusy(true);
    setNotice('');
    try {
      const selected = await api<ArchiveEntry>('/sessions/' + id);
      if (request !== lastArchiveRequest.current) return;
      setArchive(selected); setMode('archived'); navigate('/');
      const name = selected.report.tic_id ? 'TIC ' + selected.report.tic_id : selected.report.target;
      try {
        const resolved = await api<Target>('/targets/resolve?query=' + encodeURIComponent(name));
        if (request === lastArchiveRequest.current) {setTarget(resolved); useTarget(resolved);}
      } catch { if (request === lastArchiveRequest.current) setNotice('Archived investigation loaded. Sky coordinates could not be resolved.'); }
    } catch (error) { if (request === lastArchiveRequest.current) setNotice(message(error)); }
    finally { if (request === lastArchiveRequest.current) setBusy(false); }
  }
  function follow(value: Job, clear: boolean) {
    stream.current?.close();
    setJob(value); setMode('live'); setEvents([]);
    if (clear) {setLive(null); setLiveResult(null);}
    const source = new EventSource('/api/jobs/' + value.id + '/events');
    stream.current = source;
    sessionStorage.setItem('exogen-job', value.id);
    source.addEventListener('activity', event => setEvents(previous => [...previous, JSON.parse(event.data) as Event]));
    source.addEventListener('snapshot', event => {
      const data = JSON.parse(event.data) as JobEvent;
      setJob(data.job); setLive(data.session);
      if (terminal(data.job)) {
        source.close();
        if (data.job.error) setNotice(data.job.error);
        api<ArchiveEntry>('/sessions/' + value.id).then(result => {
          if (stream.current === source) setLiveResult(result);
        }).catch(() => { /* Partial sessions may have no published artifact. */ });
      }
    });
    source.onerror = () => {
      if (stream.current === source) {
        setNotice('The progress stream was interrupted. The server checkpoint is retained.');
      }
    };
  }
  useEffect(() => {
    const id = sessionStorage.getItem('exogen-job');
    if (!id) return;
    const controller = new AbortController();
    api<Job>('/jobs/' + id,{signal:controller.signal}).then(saved => {
      if (!controller.signal.aborted && !stream.current) follow(saved,true);
    }).catch(() => {if (!controller.signal.aborted) sessionStorage.removeItem('exogen-job');});
    return () => controller.abort();
  }, []);
  async function launch(event: FormEvent) {
    event.preventDefault();
    if (observationLookup?.state !== 'ready' || observationLookup.data.status !== 'available') return;
    setBusy(true); setNotice('');
    try {
      const created = await post<Job>('/jobs',config);
      follow(created,true);
    }
    catch (error) {setNotice(message(error));}
    finally {setBusy(false);}
  }
  async function action(name: 'cancel' | 'resume') {
    if (!job) return;
    setBusy(true); setNotice('');
    try {
      const updated = await post<Job>('/jobs/' + job.id + '/' + name);
      if (name === 'resume') follow(updated,false);
      else setJob(updated);
    } catch (error) {setNotice(message(error));}
    finally {setBusy(false);}
  }
  async function search(event: FormEvent) {
    event.preventDefault();
    if (!query.trim()) return;
    setSearching(true); setNotice('');
    try {
      const resolved = await api<Target>('/targets/resolve?query=' + encodeURIComponent(query));
      setTarget(resolved); useTarget(resolved);
      if (!['/','/sky','/missions'].includes(pathname)) navigate('/sky');
    } catch (error) {setNotice(message(error));}
    finally {setSearching(false);}
  }
  const selectedPage = [...NAV,...SYSTEM].find(([path]) => path === pathname)?.[1] || 'Planetary Explorer';
  const controls = <ResearchControls config={config} setConfig={setConfig} job={job} launch={launch}
    lookup={observationLookup} retryLookup={() => {setLookup(null);setLookupRetry(value=>value+1);}}
    cancel={() => void action('cancel')} resume={() => void action('resume')} reset={() => useTarget(target)} busy={busy}/>;
  const sky = <VisualizationBoundary fallback={<Empty text="The sky atlas could not load."/>}>
    <Suspense fallback={<Loading text="Loading sky atlas"/>}><SkyViewer target={target} onUse={() => {
      useTarget(target); if (pathname === '/sky') navigate('/missions');
      else document.getElementById('research-controls')?.scrollIntoView({block:'nearest'});
    }}/></Suspense></VisualizationBoundary>;
  const status = <ScientificStatus health={health} target={target} session={activeSession} job={job}
    archived={mode === 'archived'} activity={activity}/>;
  const openDemo = () => {if (health?.demo) void openArchive(health.demo);};
  return <div className="app-shell">
    <aside className={'sidebar ' + (mobile ? 'mobile-open' : '')}>
      <Link to="/" className="brand" onClick={() => setMobile(false)}><Logo/><div><strong>EXOGEN</strong><span>SCIENTIFIC OBSERVATORY</span></div></Link>
      <div className="nav-container">
        <div className="nav-label">OBSERVATORY</div>
        <nav aria-label="Observatory navigation">{NAV.map(([path,label,Icon]) => <NavLink key={path} end={path === '/'} to={path}
          onClick={() => setMobile(false)}><Icon size={17}/><span>{label}</span><ChevronRight size={13} className="nav-arrow"/></NavLink>)}</nav>
        <div className="nav-label system-label">SYSTEM</div>
        <nav aria-label="System navigation">{SYSTEM.map(([path,label,Icon]) => <NavLink to={path} key={path}
          onClick={() => setMobile(false)}><Icon size={17}/><span>{label}</span></NavLink>)}</nav>
      </div>
      <div className="sidebar-footer"><div className="footer-icon"><Orbit size={17}/></div>
        <div><strong>EXOGEN Workspace</strong><small>Local observer interface</small></div></div>
    </aside>
    {mobile && <button className="overlay" aria-label="Close navigation" onClick={() => setMobile(false)}/>}
    <div className="workspace">
      <header className="topbar">
        <button className="icon-button mobile-menu" type="button" aria-label="Open navigation" onClick={() => setMobile(!mobile)}><Menu size={19}/></button>
        <form className="search" role="search" onSubmit={search}><Search size={17}/>
          <input aria-label="Search astronomical target" ref={searchInput} value={query} onChange={e => setQuery(e.target.value)}
            placeholder="Search target name or TIC ID…" maxLength={80}/>
          {query ? <button type="submit" className="text-button" disabled={searching}>{searching ? 'Resolving' : 'Resolve'}</button>
            : <span className="keyboard"><Command size={12}/> K</span>}
        </form>
        <div className="top-actions">
          <Link className="top-session" to={mode === 'archived' ? '/archive' : '/scientist'} title="Current research session">
            <i className={'dot ' + (mode === 'archived' ? 'blue' : 'green')}/>
            <span>{activeSession?.target || 'No session'}<small>{mode === 'archived' ? 'Archived session' : jobLabel(job)}</small></span></Link>
          <span className={'connection ' + (health ? 'positive' : 'warning')}><i className={'dot ' + (health ? 'green' : 'amber')}/>
            {health ? 'Backend online' : 'Backend unavailable'}</span>
          <button className="icon-button" aria-label="Notifications" onClick={() => setNotifications(!notifications)}><Bell size={18}/></button>
          <button className="icon-button" aria-label="Fullscreen workspace" onClick={() => {
            const action = document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
            void action.catch(() => setNotice('Fullscreen is unavailable in this browser.'));
          }}><Maximize size={17}/></button>
        </div>
      </header>
      {notifications && <div className="notification panel" role="status">
        <strong>Notifications</strong><p>{notice || (health ? 'Connected to the local EXOGEN API.' : 'Backend unavailable.')}</p>
        <button className="text-button" onClick={() => setNotifications(false)}>Close</button></div>}
      <main>
        <motion.div className="page-heading" initial={{opacity:0,y:5}} animate={{opacity:1,y:0}}>
          <div><div className="breadcrumb">Observatory <ChevronRight size={12}/> {selectedPage}</div>
            <h1>{selectedPage}</h1>
            <p>{pathname === '/' ? 'Beyond the known. Into the unknown.' : ({
              '/sky':'Explore calibrated coordinates and archival survey imagery.',
              '/missions':'Configure, run and resume scientific investigations.',
              '/laboratory':'Photometry, transit detection and verification products.',
              '/scientist':'Recorded decisions, hypotheses and scientific evidence.',
              '/ml':'Catalog inference, uncertainty and photometric research.',
              '/archive':'Browse and compare saved investigations.',
              '/planetary':'Explore a schematic orbit and its photometric signature.',
            } as Record<string,string>)[pathname]}</p></div>
          <div className="mode-switch" aria-label="Research mode">
            <button type="button" className={mode === 'archived' ? 'selected' : ''} onClick={() => setMode('archived')}><Archive size={15}/> Archived</button>
            <button type="button" className={mode === 'live' ? 'selected' : ''} onClick={() => setMode('live')}><Radio size={15}/> Live research</button>
          </div>
        </motion.div>
        {notice && <div className="notice" role="alert"><span>{notice}</span><button aria-label="Dismiss notification" onClick={() => setNotice('')}><X size={17}/></button></div>}
        <VisualizationBoundary key={pathname} fallback={<Empty text="This workspace view could not be displayed."/>}>
        <Suspense fallback={<Loading/>}>
        <Routes>
          <Route path="/" element={<>
            <div className="mission-grid">
              <div className="main-column">{sky}{controls}</div>{status}
            </div>
            <div className="mission-lower"><ActivityList events={activity} archived={mode === 'archived'} compact/>
              <section className="panel"><div className="panel-title"><div className="title-group"><Orbit size={17}/><h2>Planetary system</h2></div>
                <Link to="/planetary" className="text-button">Open explorer <ArrowUpRight size={13}/></Link></div>
                <div className="orbit-preview"><div className="orbit-ring"><i/><b/></div><div><strong>{activeSession?.target ?? 'No research target'}</strong>
                  <p>{activeSession?.detection ? fixed(activeSession.detection.period_days,6) + ' d measured period' : 'Measured orbit unavailable'}</p></div></div>
              </section></div>
          </>}/>
          <Route path="/sky" element={<div className="mission-grid"><div className="main-column">{sky}
            <section className="panel section-pad"><h2>Coordinate provenance</h2><p>{target.name} · {target.source}</p>
              <a className="text-button" href={target.source_url} target="_blank" rel="noreferrer">Open catalog source <ArrowUpRight size={14}/></a></section></div>{status}</div>}/>
          <Route path="/missions" element={<div className="mission-grid"><div className="main-column">{controls}
            <ActivityList events={activity} archived={mode === 'archived'}/></div>{status}</div>}/>
          <Route path="/laboratory" element={<Laboratory entry={entry} showErrors={showUnits}/>}/>
          <Route path="/scientist" element={<Scientist session={activeSession} activity={activity} archived={mode === 'archived'}/>}/>
          <Route path="/ml" element={<MachineLearning/>}/>
          <Route path="/archive" element={<ResearchArchive open={openArchive}/>}/>
          <Route path="/planetary" element={<Planetary detection={activeSession?.detection} target={activeSession?.target}/>}/>
          <Route path="/settings" element={<section className="panel section-pad settings-panel">
            <h2>Workspace settings</h2><label className="check"><input type="checkbox" checked={showUnits} onChange={e => setShowUnits(e.target.checked)}/> Show measurement error bars in the laboratory</label>
            <p>Backend {health ? 'online' : 'unavailable'} · Gemini {health?.gemini ?? 'unavailable'}</p>
            <button className="secondary" onClick={openDemo} disabled={!health?.demo}><Archive size={16}/> Restore WASP-18 demonstration</button>
          </section>}/>
          <Route path="/about" element={<section className="panel section-pad about-panel"><Logo/><h2>EXOGEN</h2>
            <p>Autonomous Scientific Observatory</p><p>Beyond the known. Into the unknown.</p>
            <p>EXOGEN investigates public astronomical measurements with a bounded, evidence-tracking scientific agent.
               Its sky atlas displays archival survey imagery. The application has no connection to a physical telescope.</p>
          </section>}/>
          <Route path="*" element={<Empty text="This workspace route does not exist."/>}/>
        </Routes></Suspense></VisualizationBoundary>
        <footer className="workspace-footer"><span><Activity size={13}/> EXOGEN Scientific Observatory</span><span>Archival sky data · Evidence-tracked research</span></footer>
      </main>
    </div>
  </div>;
}

createRoot(document.getElementById('root')!).render(<MotionConfig reducedMotion="user"><BrowserRouter><App/></BrowserRouter></MotionConfig>);
