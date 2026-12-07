import {useState} from 'react';
import {BrainCircuit, GitBranch} from 'lucide-react';
import {ActivityList} from './Mission';
import {fixed,title,type Activity,type Evidence,type Session} from './api';
import {Empty} from './ui';

export default function Scientist({session,activity,archived}: {session:Session|null;activity:Activity[];archived:boolean}) {
  const [selected,setSelected] = useState<{run:string;index:number} | null>(null);
  const [evidenceChoice,setEvidenceChoice] = useState<Evidence|null>(null);
  if (!session) return <section className="panel"><Empty text="Load a research session or launch a live investigation."/></section>;
  const decisions = activity.filter(event=>event.event==='decision');
  const node = selected?.run===session.research_id ? decisions[selected.index] : undefined;
  const outputs = node ? session.blind_evidence.filter(row=>row.tool===node.tool) : [];
  const associated = node && Array.isArray(node.evidence_ids) ?
    session.blind_evidence.filter(row=>node.evidence_ids instanceof Array && node.evidence_ids.includes(row.evidence_id)) : [];
  const plan = session.initial_plan;
  return <div className="detail-layout">
    <section className="panel">
      <div className="panel-title"><div className="title-group"><BrainCircuit size={16}/><h2>{session.target} · Research objective</h2></div>
        <span className="micro">{archived?'ARCHIVED RESEARCH':'LIVE RESEARCH'}</span></div>
      <div className="section-pad"><p>{session.objective}</p>
        <b>{title(session.blind_assessment)}</b><p>{title(session.provider)} · {session.tool_calls} tool calls · {session.llm_calls} LLM calls · {fixed(session.elapsed_seconds,1)} s</p>
        {plan ? <><h3>Initial plan</h3><p>{plan.focus}</p><p>{plan.experiments.map(title).join(' → ')}</p></> : <p>Initial plan unavailable</p>}
        {session.plan_revisions?.length ? <details><summary>Plan revisions ({session.plan_revisions.length})</summary>
          {session.plan_revisions.map((item,i)=><p key={i}>{i+1}. {item.experiments.map(title).join(' → ')}</p>)}</details> : null}
      </div>
    </section>
    <section className="panel">
      <div className="panel-title"><div className="title-group"><GitBranch size={16}/><h2>Executed workflow</h2></div><span className="micro">{decisions.length} DECISIONS</span></div>
      {decisions.length ? <div className="workflow" aria-label="Chronological decisions">
        {decisions.map((event,index)=><button key={index} aria-pressed={node===event}
          onClick={()=>{setSelected({run:session.research_id,index});setEvidenceChoice(null);}}>
          <small>{title(event.mode)} · {fixed(event.elapsed_seconds,1)}s</small>{title(event.tool)}</button>)}
        </div> : <Empty text="No tool selections have been recorded."/>}
      {node && <div className="record-detail"><div><b>{title(node.tool)} · recorded decision</b></div>
        <pre>{JSON.stringify(node,null,2)}</pre>
        <div className="evidence-links">{[...new Map([...outputs,...associated].map(row=>[row.evidence_id,row])).values()].map(row=>
          <button className="secondary" onClick={()=>setEvidenceChoice(row)} key={row.evidence_id}>{row.evidence_id} · {title(row.tool)}</button>)}</div>
        {evidenceChoice && <pre>{JSON.stringify(evidenceChoice,null,2)}</pre>}
        {node.mode==='post_freeze' && session.benchmark && <pre>{JSON.stringify(session.benchmark,null,2)}</pre>}
      </div>}
    </section>
    <div className="two-column" style={{marginTop:0}}>
      <ActivityList events={activity} archived={archived}/>
      <section className="panel">
        <div className="panel-title"><h2>Hypotheses and open questions</h2></div>
        <div className="hypotheses">{session.hypotheses.map(item=><div key={item.hypothesis} className="hypothesis">
          <strong>{item.hypothesis} · {item.title}</strong><p>{title(item.qualitative_assessment)}</p>
          <p>Supporting evidence · {item.supporting_evidence.join(', ') || 'Unavailable'}</p>
          <p>Contradictory evidence · {item.contradictory_evidence.join(', ') || 'Unavailable'}</p>
          {item.missing_evidence.length > 0 && <p>Missing · {item.missing_evidence.join('; ')}</p>}
        </div>)}
        {session.unresolved_questions.map(question=><p key={question} className="hypothesis">{question}</p>)}
        {!session.hypotheses.length && !session.unresolved_questions.length && <Empty text="No hypothesis updates are available."/>}</div>
      </section>
    </div>
  </div>;
}
