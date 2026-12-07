import {useEffect, useRef, useState} from 'react';
import {Crosshair, Grid2X2, Maximize, Minus, Plus, RotateCcw, Satellite} from 'lucide-react';
import type {Target} from './api';
import {defaultTarget} from './api';

interface Catalog {addSources: (source: unknown[]) => void; removeAll: () => void}
interface Viewer {
  gotoRaDec: (ra: number, dec: number) => void;
  setFov: (degree: number) => void;
  getFov: () => number[];
  getRaDec: () => number[];
  setCooGrid: (options: {enabled: boolean}) => void;
  setImageSurvey: (survey: string) => void;
  addCatalog: (catalog: Catalog) => void;
  on: (name: string, callback: () => void) => void;
  destroy?: () => void;
}
interface Atlas {
  init: Promise<unknown>;
  aladin: (element: HTMLElement, options: Record<string, unknown>) => Viewer;
  catalog: (options: Record<string, unknown>) => Catalog;
  source: (ra: number, dec: number, data: Record<string, string>) => unknown;
}

const DEFAULT_FOV = 1.65;
const SURVEYS = [
  ['https://alasky.cds.unistra.fr/DSS/DSSColor', 'DSS2 Color'],
  ['https://alasky.cds.unistra.fr/2MASS/Color', '2MASS Color'],
  ['https://alasky.cds.unistra.fr/Pan-STARRS/DR1/color-z-zg-g', 'Pan-STARRS DR1'],
];

export default function SkyViewer({target, onUse}: {target: Target; onUse?: () => void}) {
  const host = useRef<HTMLDivElement>(null);
  const sky = useRef<HTMLDivElement>(null);
  const viewer = useRef<Viewer | null>(null);
  const catalog = useRef<Catalog | null>(null);
  const atlas = useRef<Atlas | null>(null);
  const currentTarget = useRef(target);
  const [grid, setGrid] = useState(true);
  const [survey, setSurvey] = useState(SURVEYS[0][0]);
  const [location, setLocation] = useState([target.ra, target.dec, DEFAULT_FOV]);
  const [phase, setPhase] = useState<'loading'|'ready'|'fallback'>('loading');
  const [failedImage, setFailedImage] = useState(false);
  const [manualFallback, setManualFallback] = useState(false);
  const [networkFallback, setNetworkFallback] = useState(false);
  const [retry, setRetry] = useState(0);
  const [error, setError] = useState('');
  currentTarget.current = target;

  function place(selected: Target, fov?: number) {
    const active = viewer.current;
    const marker = catalog.current;
    if (!active || !marker || !atlas.current) return;
    active.gotoRaDec(selected.ra, selected.dec);
    if (fov) active.setFov(fov);
    marker.removeAll();
    marker.addSources([atlas.current.source(selected.ra, selected.dec, {name:selected.name})]);
    setLocation([selected.ra, selected.dec, active.getFov()[0]]);
  }

  useEffect(() => {
    let disposed = false;
    const container = host.current;
    let instance: Viewer | undefined;
    const timer = window.setTimeout(() => {
      if (!viewer.current) setPhase('fallback');
    }, 8000);
    async function start() {
      try {
        const lib = (await import('aladin-lite')).default as unknown as Atlas;
        await lib.init;
        if (disposed || !container) return;
        atlas.current = lib;
        const selected = currentTarget.current;
        instance = lib.aladin(container, {
          target: selected.ra + ' ' + selected.dec, survey: SURVEYS[0][0], fov:DEFAULT_FOV,
          cooFrame:'equatorial', showCooGrid:true, showCooGridControl:false, showProjectionControl:false,
          gridOptions:{color:'#7eaeda',opacity:.38,thickness:1,labelSize:10},
          showZoomControl:false, showFullscreenControl:false, showShareControl:false,
          showLayersControl:false, showSettingsControl:false, showGotoControl:false,
          showContextMenu:false, showStatusBar:false, showCooLocation:false, showReticle:false, showFov:false,
          showSimbadPointerControl:false, mode:'dark',
          inertia:!window.matchMedia('(prefers-reduced-motion: reduce)').matches,
        });
        viewer.current = instance;
        catalog.current = lib.catalog({name:'Selected target', color:'#6DE5FF', sourceSize:23, shape:'plus',
          onClick:'showPopup'});
        instance.addCatalog(catalog.current);
        const update = () => {
          if (disposed || !viewer.current) return;
          const [ra, dec] = viewer.current.getRaDec();
          const [fov] = viewer.current.getFov();
          setLocation([ra, dec, fov]);
        };
        instance.on('positionChanged', update);
        instance.on('zoomChanged', update);
        const canvas = container.querySelector('canvas');
        canvas?.addEventListener('webglcontextlost', () => {if (!disposed) setPhase('fallback');});
        place(selected, DEFAULT_FOV);
        setPhase('ready');
      } catch (error) { if (!disposed) { setError(error instanceof Error ? error.message : 'Atlas could not initialize.'); setPhase('fallback'); } }
    }
    void start();
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      viewer.current = null;
      instance?.destroy?.();
      container?.replaceChildren();
    };
  }, []);

  useEffect(() => {place(target, DEFAULT_FOV); setFailedImage(false);}, [target]);
  useEffect(() => {
    if (phase !== 'ready' || manualFallback) return;
    const abort = new AbortController();
    const timeout = window.setTimeout(() => abort.abort('timeout'), 9000);
    fetch(survey + '/properties', {signal:abort.signal}).then(result => {
      setNetworkFallback(!result.ok);
    }).catch(() => {
      if (!abort.signal.aborted || abort.signal.reason === 'timeout') setNetworkFallback(true);
    }).finally(() => window.clearTimeout(timeout));
    return () => {window.clearTimeout(timeout);abort.abort();};
  }, [phase,survey,manualFallback,retry]);
  const ready = phase === 'ready' && !manualFallback && !networkFallback;
  const demo = target.tic === defaultTarget.tic;
  const [ra, dec, fov] = ready ? location : [target.ra, target.dec, DEFAULT_FOV];
  const label = SURVEYS.find(s => s[0] === survey)?.[1];
  const zoom = (factor: number) => {
    if (viewer.current) viewer.current.setFov(Math.min(180, Math.max(.0005, viewer.current.getFov()[0]*factor)));
  };
  const fullscreen = () => {
    const action = document.fullscreenElement ? document.exitFullscreen() : sky.current?.requestFullscreen();
    void action?.catch(() => setError('Fullscreen is unavailable in this browser.'));
  };

  return <section className="panel sky-panel" aria-label="Sky atlas">
    <div className="panel-title"><div className="title-group"><Satellite size={17}/><h2>Sky atlas</h2></div>
      <span className="tag"><i/> ARCHIVAL SURVEY</span></div>
    <div className="sky-window" ref={sky}>
      <div ref={host} className={'atlas ' + (ready ? 'atlas-visible' : '')} aria-label="Interactive archival sky survey"/>
      {!ready && demo && !failedImage &&
        <img className="survey-fallback" src="/wasp18-dss2.jpg" alt="Archival DSS2 color survey cutout centered on WASP-18"
          onError={() => setFailedImage(true)} />}
      {!ready && (!demo || failedImage) && <div className="sky-unavailable">
        <Satellite size={30}/><strong>{phase === 'loading' ? 'Connecting to sky atlas' : 'Survey imagery unavailable'}</strong>
        <span>Target coordinates and local research are still available.</span></div>}
      {!ready && demo && !failedImage && <span className="fixed-target"><Crosshair size={28}/></span>}
      <div className="sky-overlay top-left"><div className="target-marker"><Crosshair size={15}/></div>
        <div><strong>{target.name}</strong><small>{target.tic ? 'TIC ' + target.tic : 'Resolved target'}</small></div>
      </div>
      <div className="sky-overlay top-right">
        <label className="screen-reader" htmlFor="survey">Survey</label>
        <select id="survey" value={ready ? survey : SURVEYS[0][0]} disabled={!ready}
          onChange={event => {const next = event.target.value; setSurvey(next); viewer.current?.setImageSurvey(next);}}>
          {SURVEYS.map(([value, name]) => <option key={value} value={value}>{name}</option>)}
        </select>
      </div>
      <div className="sky-tools" aria-label="Sky controls">
        <button className="icon-button" onClick={() => zoom(.65)} disabled={!ready} aria-label="Zoom in" title="Zoom in"><Plus size={17}/></button>
        <button className="icon-button" onClick={() => zoom(1.5)} disabled={!ready} aria-label="Zoom out" title="Zoom out"><Minus size={17}/></button>
        <button className="icon-button" onClick={() => place(target)} disabled={!ready} aria-label="Center target" title="Center target"><Crosshair size={17}/></button>
        <button className={'icon-button ' + (grid && ready ? 'pressed' : '')} disabled={!ready} aria-pressed={grid}
          onClick={() => {viewer.current?.setCooGrid({enabled:!grid}); setGrid(!grid);}} aria-label="Equatorial grid" title="Equatorial grid"><Grid2X2 size={17}/></button>
        <button className="icon-button" onClick={() => place(target, DEFAULT_FOV)} disabled={!ready} aria-label="Reset sky view" title="Reset sky view"><RotateCcw size={16}/></button>
        <button className="icon-button" onClick={fullscreen} aria-label="Fullscreen sky atlas" title="Fullscreen sky atlas"><Maximize size={16}/></button>
      </div>
      <div className="sky-overlay sky-readout">
        <span>RA <b>{ra.toFixed(5)}°</b></span><span>DEC <b>{dec.toFixed(5)}°</b></span>
        <span>FOV <b>{fov.toFixed(2)}°</b></span>
      </div>
      {ready && <label className="fov-select"><span className="screen-reader">Field of view</span>
        <select value="" onChange={e => viewer.current?.setFov(Number(e.target.value))}>
          <option value="" disabled>Set FOV</option>{[.1,.5,1.65,5,15,45].map(v => <option key={v} value={v}>{v}°</option>)}
        </select></label>}
    </div>
    <div className="sky-caption"><span><i className={ready ? 'dot blue' : 'dot amber'}/>
      {ready ? label + ' · CDS Aladin Lite' : demo && !failedImage ? 'DSS2 · cached survey cutout' : 'Survey imagery unavailable'}</span>
      <div>{error && phase === 'ready' && <span role="status">{error}</span>}
        {phase === 'ready' && <button className="text-button" onClick={() => {
          if (networkFallback && !manualFallback) setRetry(value => value+1);
          else setManualFallback(!manualFallback);
        }}>{manualFallback ? 'Interactive atlas' : networkFallback ? 'Retry atlas' : 'Survey fallback'}</button>}
        {onUse && <button className="text-button" onClick={onUse}>Use this target</button>}
      </div>
    </div>
    {!ready && phase !== 'loading' && <p className="sky-fallback-note">
      {demo && !failedImage
        ? 'The cached DSS2 cutout is a fixed archival image. Pan, zoom and survey switching require the interactive atlas.'
        : 'The interactive survey is unavailable. A cached sky cutout is available for WASP-18 only.'}
      {' '}Sky imagery is independent of TESS light-curve availability.
    </p>}
  </section>;
}
