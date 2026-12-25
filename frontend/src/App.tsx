import React,{useState,useEffect,useRef} from 'react'
import {createRoot} from 'react-dom/client'
import {LineChart,Line,XAxis,YAxis,Tooltip,ResponsiveContainer,CartesianGrid} from 'recharts'
import {Fingerprint,ScanLine,History,ChartNoAxesColumn,Sun,Moon,ShieldCheck,FileSearch,UploadCloud,RotateCcw,X,Trash2,FlaskConical,Play,ArrowRight,ChevronRight,LockKeyhole,Activity,LoaderCircle,Copy,AlertTriangle,CheckCircle2,Search} from 'lucide-react'
import './style.css'

type Result={label:string,id:string,date:string,reason:string,replay:string,scores:Record<string,number>,latency_ms:number,images:Record<string,string>,sample:string,expected:string}
const labels:Record<string,string>={'ORIGINAL':'Likely genuine signature','AI-GENERATED':'Suspected signature spoofing',FRAUD:'Suspected signature forgery',INCONCLUSIVE:'Additional verification required'}
const cases:Record<string,string>={original:'Original',ai_generated:'AI-generated',fraud:'Fraud',replay:'Replay',unknown:'Unknown',low_quality:'Low quality',blank:'Blank',simulation:'Simulated edit'}
const link=(key:string)=>'/api/test-samples/'+key
async function api(path:string,method='GET',body?:FormData){
 const r=await fetch('/api/'+path,{method,body})
 if(!r.ok)throw Error((await r.json()).detail||'Request failed')
 return r.json()
}

function Input({i,file,update}:{i:number,file?:File,update:(f?:File)=>void}){
 const input=useRef<HTMLInputElement>(null)
 const [url,set]=useState('')
 const [over,drag]=useState(false)
 useEffect(()=>{const src=file?URL.createObjectURL(file):'';set(src);return ()=>URL.revokeObjectURL(src)},[file])
 return <section className="flex-1 min-w-0">
 <h3><span className="number">0{i+1}</span>{i?'Testing signature':'Original reference signature'}{file&&<button className="ml-auto" aria-label="Remove" onClick={()=>update()}><X size={16}/></button>}</h3>
 <input ref={input} type="file" hidden aria-label={i?'Testing signature':'Original reference signature'} accept=".png,.jpg,.jpeg" onChange={e=>{update(e.target.files?.[0]);e.target.value=''}}/>
 <button className={'drop '+(over?'over':'')} onClick={()=>input.current?.click()} onDragOver={e=>{e.preventDefault();drag(true)}} onDragLeave={()=>drag(false)} onDrop={e=>{e.preventDefault();drag(false);update(e.dataTransfer.files[0])}}>
 {file?<><img src={url} alt={i?'Test preview':'Reference preview'}/><strong>Replace image</strong></>:<><span className="upload"><UploadCloud size={25}/></span><b>Drop signature here</b><span>or <strong>browse files</strong></span><small>PNG, JPG, JPEG · Up to 6 MB</small></>}
 </button></section>
}

function Evidence({r}:{r:Result}){
 return <article className="panel mt-5" id="evidence">
 <div className="flex flex-wrap gap-3 items-center justify-between"><h2 className={r.label}>{r.label} — {labels[r.label].toUpperCase()}</h2><small>{r.latency_ms} ms</small></div>
 <p>{r.reason}</p>{r.replay&&<p className="warning"><Copy size={16}/> {r.replay} · Review possible replay</p>}
 <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3 my-5">{Object.entries(r.scores).map(([k,v])=><div key={k} className="score">{k}<b>{v.toFixed(3)}</b><div><i style={{width:Math.max(0,Math.min(100,100*v))+'%'}}/></div></div>)}</div>
 <p>Model scores are uncalibrated. Anomaly ratios above 1 trigger review. The forgery proxy measures mismatch only.</p>
 {Object.keys(r.images||{}).length>0&&<><h2 className="mt-6">Forensic views</h2><p>Maps show feature responses. They cannot establish fraud. Transformer attention is unavailable in demo mode.</p>
 <div className="grid grid-cols-2 lg:grid-cols-3 gap-4 mt-4">{Object.entries(r.images).map(([k,v])=><figure key={k}><img src={v}/><figcaption>{k}</figcaption></figure>)}</div></>}
 </article>
}

function Archive(){
 const [rows,set]=useState<Result[]>([]),[q,search]=useState(''),[filter,choose]=useState(''),[error,warn]=useState('')
 const refresh=()=>api('history').then(set).catch(e=>warn(e.message))
 useEffect(()=>{refresh()},[])
 async function remove(id?:string){if(confirm(id?'Delete this analysis?':'Delete all local analysis history?'))try{await api('history'+(id?'/'+id:'?confirm=true'),'DELETE');refresh()}catch(e:any){warn(e.message)}}
 return <article className="panel"><div className="flex flex-wrap items-center gap-4 mb-5"><Search/><input placeholder="Search records" value={q} onChange={e=>search(e.target.value)}/><select onChange={e=>choose(e.target.value)}><option value="">All classifications</option>{Object.keys(labels).map(k=><option key={k}>{k}</option>)}</select>
 <a href="/api/history/export">JSON</a><a href="/api/history/export?format=csv">CSV</a><button onClick={()=>remove()}><Trash2/>Clear history</button></div>
 {error}{!rows.length&&<p>No local records yet.</p>}{rows.filter(r=>(!filter||r.label===filter)&&JSON.stringify(r).toLowerCase().includes(q.toLowerCase())).map(r=><div key={r.id} className="row"><details className="grow"><summary><b className={r.label}>{r.label}</b> · {new Date(r.date).toLocaleString()} {r.replay}</summary><p>{r.reason}</p>{Object.entries(r.scores).map(([k,v])=><small key={k}>{k} {v} · </small>)}</details><button aria-label="Delete record" onClick={()=>remove(r.id)}><Trash2/></button></div>)}</article>
}
function Chart({rows,x,lines}:{rows:any[],x:string,lines:string[]}){
 return <ResponsiveContainer width="100%" height={170}><LineChart data={rows}><CartesianGrid strokeDasharray="4 4" opacity={.25}/><XAxis dataKey={x} type="number" domain={['dataMin','dataMax']} tickCount={4}/><YAxis width={42}/><Tooltip/>{lines.map((k,i)=><Line dataKey={k} stroke={i?'#12b899':'#8060ff'} strokeWidth={2} dot={false} key={k}/>)}</LineChart></ResponsiveContainer>
}
function Performance(){
 const [m,set]=useState<any>()
 useEffect(()=>{api('metrics').then(set).catch(()=>set(null))},[])
 if(!m)return <p>{m===null?'Metrics unavailable':'Loading metrics…'}</p>
 return <><article className="panel"><h2>Held-out synthetic writers</h2><p>40 writers · 160 identity pairs · 160 manipulation trials · {m.rejected} image outliers. These measurements do not estimate real-world accuracy.</p>
 <p>{m.MB.toFixed(2)} MB checkpoint · {m.pair_forward_ms.toFixed(2)} ms neural forward per pair · {m.RSS_MB.toFixed()} MB resident memory</p>
 <h3 className="mt-5">Training loss (violet) and validation loss (green)</h3><Chart rows={m.logs} x="epoch" lines={['training','validation']}/></article>
 <div className="grid md:grid-cols-2 gap-5 my-5">{Object.keys(m.models).map(k=>{const a=m.models[k];return <article key={k} className="panel min-w-0"><h2>{k}</h2>{Object.keys(a).filter(s=>typeof a[s]==='number').map(s=><div className="row" key={s}>{s}<b>{a[s].toFixed(4)}</b></div>)}<p>Confusion matrix [negative, positive] · {JSON.stringify(a.confusion)}</p><h3>ROC and error rates</h3><Chart rows={a.curves} x="FPR" lines={['TPR','FNR']}/></article>})}</div>
 {m.gates&&<article className="panel mb-5"><h2>Acceptance ablation</h2><p>200 trials per row including 40 simulated attacks. Review counts as rejection. Spoof robustness uses 120 probes per condition.</p>{Object.keys(m.gates).map(k=><div key={k} className="row">{k}<span>{(100*m.gates[k].accuracy).toFixed(1)}% accuracy · {m.gates[k].accepted_attacks} attacks accepted · {m.gates[k].rejected_matches} matches rejected</span></div>)}</article>}
 <p>NOT RUN · {m.models['Compact V2']?'':'Compact ConvNeXt V2, '}{m.gates?'':'acquisition robustness, '}foundation models, cross-dataset and unseen-family benchmarks, full research fusion.</p></>
}
function App(){
 const [page,go]=useState(0),[dark,theme]=useState(localStorage.theme==='dark'),[info,set]=useState<any>()
 const [files,change]=useState<(File|undefined)[]>([]),[result,show]=useState<Result>(),[busy,wait]=useState(false),[error,warn]=useState(''),[batch,all]=useState<Result[]>([]),[selected,pick]=useState('')
 useEffect(()=>{api('models').then(set).catch(()=>warn('Model unavailable. Check backend readiness.'))},[])
 useEffect(()=>{document.documentElement.classList.toggle('night',dark);localStorage.theme=dark?'dark':'light'},[dark])
 function clear(){change([]);show(undefined);all([]);warn('');pick('')}
 async function attempt(fn:()=>Promise<void>){wait(true);warn('');try{await fn()}catch(e:any){warn(e.message)}finally{wait(false)}}
 async function choose(key:string){
   clear()
   const pair=await Promise.all(['reference',key].map(async id=>{const res=await fetch(link(id));if(!res.ok)throw Error('Sample unavailable');return new File([await res.blob()],id+'.png',{type:'image/png'})}))
   change(pair);pick(key)
 }
 async function analyze(){
  const form=new FormData()
  form.append('reference_signature',files[0]!);form.append('test_signature',files[1]!)
  show(undefined);all([]);show(await api('verify','POST',form))
  setTimeout(()=>document.getElementById('evidence')?.scrollIntoView({behavior:'smooth',block:'start'}),100)
 }
 return <><header><nav><div className="brand"><span><Fingerprint size={26}/></span>Siamese-SpoofNet <em>2027</em></div>
 <div className="tabs">{['Verify','History','Performance'].map((label,i)=>{const Icon=[ScanLine,History,ChartNoAxesColumn][i];return <button key={label} onClick={()=>{go(i);if(i!==0)clear()}} className={page===i?'active':''}><Icon/>{label}</button>})}</div>
 <button className="mode" aria-label="Toggle theme" onClick={()=>theme(!dark)}>{dark?<Sun/>:<Moon/>}</button></nav></header>
 <main><div className="intro"><div><div className="kicker"><FlaskConical size={14}/> DEMONSTRATION MODE</div><h1>{['Signature verification','Analysis history','Model performance'][page]}</h1><p>{['Compare two signatures for identity, manipulation and replay evidence.','Review and manage locally stored results.','Inspect measured results from the demonstration models.'][page]}</p></div>
 {!page&&<button onClick={clear} disabled={busy}><RotateCcw/>Reset</button>}</div>
 {page===1?<Archive/>:page===2?<Performance/>:<>
 <fieldset disabled={busy} className="panel">
 <div className="flex flex-col sm:flex-row gap-6">{[0,1].map(i=><Input key={i} i={i} file={files[i]} update={f=>{
  if(f&&(!['image/png','image/jpeg'].includes(f.type)||f.size>6291456)){warn('Choose a PNG or JPEG up to 6 MB.');return}
  const next=[...files];next[i]=f;clear();change(next)
 }}/>)}</div>
 <div className="actions"><p><LockKeyhole size={15}/> Images are processed locally</p><button className="clear" onClick={clear}>Clear</button><button className="primary" disabled={!info||!files[0]||!files[1]||busy} onClick={()=>attempt(analyze)}>{busy?<LoaderCircle className="animate-spin"/>:<ScanLine/>}{busy?'Processing…':'Analyze Signature'}<ArrowRight/></button></div>
 </fieldset>
 {error&&<p role="alert" className="warning">{error}</p>}
 {result&&<Evidence r={result}/>}
 <article className="panel mt-5"><div className="flex flex-wrap items-center justify-between gap-2"><h2><FlaskConical/>Test samples</h2><button className="run" disabled={busy} onClick={()=>attempt(async()=>{clear();all(await api('test-samples/run-all','POST'))})}><Play/>Run all test cases</button></div>
 <p>Select a fictional pair to fill both fields, then analyze or replace either image.</p>
 <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 mt-5">{Object.entries(cases).map(([key,title])=><button className={'sample '+(selected===key?'chosen':'')} key={key} disabled={busy} onClick={()=>attempt(()=>choose(key))} aria-label={'Test '+title}><img src={link(key)} alt=""/><span>{title}</span></button>)}</div>
 {batch.map(r=><div key={r.id} className="row"><b>{cases[r.sample]}</b><span className={r.label}>{r.label}</span>{r.replay}<small>{(r.expected==='REPLAY'?r.replay:r.label===r.expected)?'PASS':'FAILED · expected '+r.expected}</small></div>)}
 </article>
 <div className="status"><span><Activity size={16}/>{info?info.version+' · '+info.device.toUpperCase():'Connecting…'}</span>{info?.branches.join('   /   ')}</div></>}
 <footer><ShieldCheck size={16}/> Research demonstration only. A prediction cannot prove authenticity, AI origin or fraudulent intent.</footer>
 </main></>
}
createRoot(document.getElementById('root')!).render(<App/>)
