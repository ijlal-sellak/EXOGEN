import {lazy,Suspense,useEffect,useState} from 'react';
import {Orbit, Pause, Play, RotateCcw} from 'lucide-react';
import {fixed,type Candidate} from './api';
import {Empty, Loading, VisualizationBoundary} from './ui';

const OrbitScene=lazy(()=>import('./OrbitScene'));
function canRender() {
  try {
    const ctx=document.createElement('canvas').getContext('webgl2');
    ctx?.getExtension('WEBGL_lose_context')?.loseContext();
    return !!ctx;
  } catch {return false;}
}
function FlatOrbit({phase}:{phase:number}) {
  const a=phase*Math.PI*2;
  return <svg viewBox="0 0 420 280" role="img" aria-label="Illustrative 2D orbit">
    <ellipse cx="210" cy="140" rx="143" ry="57" fill="none" stroke="#52678d"/>
    <circle cx="210" cy="140" r="34" fill="#eeb775"/>
    <circle cx={210+143*Math.sin(a)} cy={140+57*Math.cos(a)} r="9" fill="#80b8e5"/>
    <text x="14" y="24" fill="#9db0cb" fontSize="12">2D schematic</text>
  </svg>;
}

export default function Planetary({detection,target}:{detection?:Candidate;target?:string}) {
  const [phase,setPhase]=useState(0);
  const [playing,setPlaying]=useState(false);
  const [speed,setSpeed]=useState(1);
  const [webgl,setWebgl]=useState(canRender);
  const [reset,setReset]=useState(0);
  useEffect(()=>{
    if (!playing) return;
    let frame=0, previous=0;
    function tick(now:number) {
      if (previous) setPhase(value=>(value+Math.min(now-previous,60)*speed/20000)%1);
      previous=now;frame=requestAnimationFrame(tick);
    }
    frame=requestAnimationFrame(tick);
    return ()=>cancelAnimationFrame(frame);
  },[playing,speed]);
  const width=detection ? Math.min(.45,detection.duration_hours/(48*detection.period_days)) : null;
  const depth=detection ? detection.depth_ppm/1e6 : null;
  const scaledPhase=phase>=.5?phase-1:phase;
  const brightness=width!==null && depth!==null && Math.abs(scaledPhase)<=width ? 1-depth : 1;
  return <section className="panel">
    <div className="panel-title"><div className="title-group"><Orbit size={18}/><h2>{target??'Planetary system'} · Transit explorer</h2></div>
      <span className="tag">ILLUSTRATIVE GEOMETRY</span></div>
    <div className="orbit-layout">
      <div className="orbit-stage">{webgl ? <VisualizationBoundary key={reset} fallback={<FlatOrbit phase={phase}/>}>
        <Suspense fallback={<Loading text="Loading orbit renderer"/>}><OrbitScene phase={phase}/></Suspense>
      </VisualizationBoundary> : <FlatOrbit phase={phase}/>}</div>
      {width!==null && depth!==null ? <svg className="transit-svg" viewBox="0 0 420 280" role="img" aria-label="Illustrative light curve synchronized to orbital phase">
        <text x="28" y="32" fill="#d2e4fa" fontSize="14">Illustrative transit light curve</text>
        <path d="M46 55V218H393M46 95H393M46 173H393" stroke="#314362" fill="none"/>
        <polyline fill="none" stroke="#61d3ff" strokeWidth="2.5"
          points={`46,95 ${220-347*width},95 ${220-347*width},173 ${220+347*width},173 ${220+347*width},95 393,95`}/>
        <line x1={220+347*scaledPhase} x2={220+347*scaledPhase} y1="56" y2="218" stroke="#9aabff" strokeDasharray="3 4"/>
        <circle cx={220+347*scaledPhase} cy={brightness<1?173:95} r="5" fill="#eec182"/>
        <text x="54" y="86" fill="#a2b1c9" fontSize="11">1.00000</text><text x="54" y="163" fill="#a2b1c9" fontSize="11">{(1-depth).toFixed(5)}</text>
        <text x="178" y="248" fill="#a2b1c9" fontSize="12">Orbital phase</text>
      </svg> : <div className="transit-svg"><Empty text="Measured transit duration and depth are unavailable. The illustrative light curve is disabled."/></div>}
    </div>
    <div className="orbit-controls">
      <button className="primary" onClick={()=>setPlaying(v=>!v)}>{playing?<Pause size={14}/>:<Play size={14}/>} {playing?'Pause':'Play'}</button>
      <label>Orbital phase<input aria-label="Orbital phase" type="range" min={0} max={.999} step={.001} value={phase} onChange={e=>setPhase(Number(e.target.value))}/><output aria-label="Current orbital phase">{fixed(phase,3)}</output></label>
      <label>Playback speed <select aria-label="Playback speed" value={speed} onChange={e=>setSpeed(Number(e.target.value))}>
        <option value={.25}>0.25×</option><option value={1}>1×</option><option value={3}>3×</option><option value={8}>8×</option></select></label>
      <button className="secondary" onClick={()=>setReset(v=>v+1)} disabled={!webgl}><RotateCcw size={14}/> Reset camera</button>
      <button className="secondary" onClick={()=>setWebgl(value=>!value)} disabled={!webgl&&!canRender()}>{webgl?'2D view':'3D view'}</button>
    </div>
    <p className="chart-info">{detection ? 'Measured BLS period '+fixed(detection.period_days,6)+' d · Depth '+fixed(detection.depth_ppm,1)+' ppm · Duration '+fixed(detection.duration_hours,2)+' h. ' : ''}
      Orbit geometry, size, color, camera and playback are schematic. The synchronized box curve uses measured photometric depth and duration where available.</p>
  </section>;
}
