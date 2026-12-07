import {useEffect,useState} from 'react';
import {FlaskConical} from 'lucide-react';
import {api, message, title, type Data} from './api';
import {Empty, Loading} from './ui';

type MlResult = {v1:Data|null; v2:Data|null; v2_evaluation:Data|null; shap:Data|null; figures:string[]};
const figNames:Record<string,string> = {
  '01_class_distribution.png':'Class distribution','05_model_comparison.png':'Model comparison',
  '06_confusion_matrix.png':'Confusion matrix','07_roc.png':'ROC curve','08_precision_recall.png':'Precision–recall curve',
  '09_reliability.png':'Calibration curve','11_shap_importance.png':'SHAP feature importance','12_shap_beeswarm.png':'SHAP global distribution',
  '13_shap_waterfall_class_0.png':'SHAP local · False positive','13_shap_waterfall_class_1.png':'SHAP local · Planet-like',
};
const field=(value:unknown)=>value&&typeof value==='object' ? value as Data : {};
const percentage=(value:unknown)=>typeof value==='number' ? (100*value).toFixed(2)+'%' : 'Unavailable';

export default function MachineLearning() {
  const [result,setResult]=useState<MlResult|null>(null);
  const [error,setError]=useState('');
  const [selected,setSelected]=useState('07_roc.png');
  useEffect(()=>{
    const abort=new AbortController();
    api<MlResult>('/ml',{signal:abort.signal}).then(setResult).catch(err=>{if(!abort.signal.aborted)setError(message(err));});
    return ()=>abort.abort();
  },[]);
  if (!result) return <section className="panel">{error ? <Empty text={error}/> : <Loading/>}</section>;
  const v1=result.v1, test=field(v1?.test), uncertainty=field(v1?.uncertainty), dataset=field(v1?.dataset);
  const total=Number(uncertainty.test_accepted)+Number(uncertainty.test_abstained);
  const accepted=typeof uncertainty.test_accepted_error==='number' ? percentage(1-uncertainty.test_accepted_error) : 'Unavailable';
  const abstained=typeof uncertainty.test_abstained==='number' && total>0 ? percentage(uncertainty.test_abstained/total) : 'Unavailable';
  const v2=result.v2, classes=field(v2?.matched_classes), outcomes=field(v2?.outcomes);
  const evaluation=field(result.v2_evaluation);
  const activeFigure=result.figures.includes(selected)?selected:result.figures[0];
  return <div className="detail-layout">
    <section className="panel">
      <div className="panel-title"><div className="title-group"><FlaskConical size={17}/><h2>V1 · NASA TOI catalog classifier</h2></div>
        <span className="micro">ARCHIVED TEST EVALUATION</span></div>
      {v1?<><div className="ml-grid">
        <div>Overall accuracy<b>{percentage(test.accuracy)}</b></div>
        <div>Accepted prediction accuracy<b>{accepted}</b></div>
        <div>Abstention rate<b>{abstained}</b></div>
      </div><div className="section-pad"><h3>Dataset and uncertainty</h3>
      <p>Source · NASA Exoplanet Archive TOI table · {String(dataset.version??'Unavailable')}</p>
      <p>Model · {title(String(v1.selected??''))} · Calibration · {title(String(v1.calibration_selected??''))}</p>
      <p>ROC-AUC · {percentage(test.roc_auc)} · PR-AUC · {percentage(test.pr_auc)} · Host-block conformal coverage · {percentage(uncertainty.test_host_simultaneous_coverage)}</p>
      <p>V1 validates the NASA TOI measurement domain. EXOGEN BLS measurements have unvalidated transfer and trigger abstention.
        Out-of-support measurements and non-singleton conformal prediction sets also trigger abstention.</p>
      <details><summary>Dataset version, class counts and model comparison</summary>
        <pre>{JSON.stringify({dataset,quality:v1.quality,comparison:v1.comparison},null,2)}</pre></details>
      <details><summary>Calibration, conformal prediction and OOD results</summary>
        <pre>{JSON.stringify({calibration:v1.test_calibration,uncertainty},null,2)}</pre></details>
      <details><summary>Recorded SHAP contributions and local explanations</summary>
        {result.shap ? <pre>{JSON.stringify(result.shap,null,2)}</pre> : <p>Unavailable</p>}</details>
      </div></>:<Empty text="The archived V1 evaluation is unavailable."/>}
    </section>
    {!!result.figures.length&&<section className="panel"><div className="panel-title"><h2>Archived diagnostic figures</h2></div>
      <div className="tab-list">{result.figures.map(name=><button key={name} aria-pressed={name===activeFigure} onClick={()=>setSelected(name)}>{figNames[name]??name}</button>)}</div>
      <img className="chart-figure" src={'/api/ml/figures/'+activeFigure} alt={figNames[activeFigure]}/>
    </section>}
    <section className="panel"><div className="panel-title"><h2>Photometric V2 research</h2><span className="tag">EXPERIMENTAL</span></div>
      {v2 ? <><div className="ml-grid">
        <div>Attempted targets<b>{String(v2.attempted)}</b></div>
        <div>Processed light curves<b>{String(v2.processed)}</b></div>
        <div>Uniquely matched signals<b>{String(outcomes.matched??0)}</b></div></div>
        <div className="section-pad"><p>Matched labels · {String(classes['1']??0)} positive and {String(classes['0']??0)} false positive.</p>
        <p>{evaluation.status==='experimental_no_model' ? 'No trained V2 model. The pilot falls below the independent host counts needed for training, calibration and testing.' : title(String(evaluation.status??''))}</p></div></>
        : <Empty text="The photometric pilot artifact is unavailable."/>}
    </section>
  </div>;
}
