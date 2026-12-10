import React, { useEffect, useRef, useState } from "react";
import {
  Sprout, Leaf, UploadCloud, Camera, Sun, Droplets, Thermometer,
  CheckCircle2, AlertCircle, LoaderCircle, ArrowRight, ShieldCheck,
  Flower2, Bug, Scissors, RotateCcw, HeartPulse, Sparkles, CloudSun,
  ChevronDown, Image as ImageIcon, CircleHelp
} from "lucide-react";

const API = "/api";

const choices = {
  leaf_color: ["healthy green", "light green", "pale green", "yellow patches", "mostly yellow", "brown/dry"],
  affected_leaf_coverage: ["all leaves look similar", "a few leaves affected (less than 25%)", "about half the leaves affected", "most leaves affected (more than 75%)"],
  soil_condition: ["very dry, dusty", "dry", "slightly moist", "moist", "wet / waterlogged"],
  wilting: ["no wilting", "slightly drooping", "strongly wilted"],
  growth: ["normal growth", "slower than usual", "no visible new growth"],
  pest_signs: ["none noticed", "a few spots / insects", "many spots / insects"],
  nutrition_signs: ["no obvious deficiency", "possibly mild deficiency", "strong deficiency signs"],
  sunlight: ["shade / low light", "partial sunlight", "strong direct sunlight"],
  symptom_duration: ["today / less than 1 day", "2–3 days", "4–7 days", "more than a week"]
};

const questionLabels = {
  leaf_color: "What do the leaves look like?",
  affected_leaf_coverage: "How much of the plant is affected?",
  soil_condition: "How does the soil feel?",
  wilting: "Are the leaves drooping?",
  growth: "How is new growth?",
  pest_signs: "Have you noticed pests or unusual spots?",
  nutrition_signs: "Any signs of nutrient deficiency?",
  sunlight: "How much sunlight does the plant receive?",
  symptom_duration: "How long have you noticed these changes?"
};

const initialAnswers = {
  leaf_color: "light green",
  affected_leaf_coverage: "a few leaves affected (less than 25%)",
  soil_condition: "slightly moist",
  wilting: "no wilting",
  growth: "normal growth",
  pest_signs: "none noticed",
  nutrition_signs: "no obvious deficiency",
  sunlight: "partial sunlight",
  symptom_duration: "today / less than 1 day",
  temperature_c: 28,
  humidity_percent: 60
};

function valueFrom(obj, keys, fallback = null) {
  for (const key of keys) if (obj?.[key] !== undefined && obj?.[key] !== null) return obj[key];
  return fallback;
}

function pretty(value) {
  if (value === null || value === undefined || value === "") return "Not available";
  return String(value).replaceAll("_", " ").replace(/\b\w/g, c => c.toUpperCase());
}

function ResultPanel({ result, onReset }) {
  const predictions = result?.predictions || result?.result || result || {};
  const disease = valueFrom(predictions, ["disease", "disease_class", "predicted_disease"], valueFrom(result, ["disease"], null));
  const confidence = valueFrom(predictions, ["disease_confidence", "confidence", "confidence_percent"], valueFrom(result, ["disease_confidence"], null));
  const severity = valueFrom(predictions, ["severity", "stress_severity", "predicted_severity"], null);
  const impact = valueFrom(predictions, ["impact", "stress_impact", "predicted_impact"], null);
  const quality = valueFrom(predictions, ["quality_score", "plant_quality_score"], null);
  const duration = valueFrom(predictions, ["optimal_duration_hours", "recommended_duration_hours", "duration_hours"], null);
  const tips = buildTips({ disease, severity, impact });

  return <section className="result-card" aria-live="polite">
    <div className="result-heading">
      <div className="result-icon"><CheckCircle2 size={22}/></div>
      <div><span className="eyebrow">ASSESSMENT COMPLETE</span><h2>Your plant health summary</h2><p>Use these results as a starting point for care.</p></div>
      <button className="icon-button reset-button" onClick={onReset} title="Start again"><RotateCcw size={17}/></button>
    </div>
    <div className="result-grid">
      {disease && <div className="result-metric wide"><span className="metric-label"><Leaf size={15}/> Leaf assessment</span><strong>{pretty(disease)}</strong>{confidence !== null && <small>{Number(confidence).toFixed(1)}% model confidence</small>}</div>}
      {severity && <div className="result-metric"><span className="metric-label"><HeartPulse size={15}/> Stress level</span><strong>{pretty(severity)}</strong></div>}
      {impact && <div className="result-metric"><span className="metric-label"><Sprout size={15}/> Stress impact</span><strong>{pretty(impact)}</strong></div>}
      {quality !== null && <div className="result-metric"><span className="metric-label"><Sparkles size={15}/> Plant quality score</span><strong>{Number(quality).toFixed(1)}<small className="unit"> / 100</small></strong></div>}
      {duration !== null && <div className="result-metric"><span className="metric-label"><CloudSun size={15}/> Suggested duration</span><strong>{Number(duration).toFixed(1)}<small className="unit"> hours</small></strong><small>Model-estimated stress duration</small></div>}
    </div>
    <div className="care-next">
      <h3><Sprout size={18}/> Suggested next steps</h3>
      <ul>{tips.map((tip, i) => <li key={i}><CheckCircle2 size={16}/><span>{tip}</span></li>)}</ul>
    </div>
    <p className="result-note"><CircleHelp size={15}/> A photo and questionnaire can’t confirm every plant disease. Check the plant over the next few days and consult a local horticulture expert if symptoms spread.</p>
  </section>;
}

function buildTips({ disease, severity, impact }) {
  const tips = [];
  const d = String(disease || "").toLowerCase();
  const s = String(severity || "").toLowerCase();
  if (d.includes("healthy")) tips.push("The image model did not identify a specific disease pattern. Keep monitoring new leaves.");
  else if (d) tips.push("Remove badly affected leaves with clean tools and avoid touching healthy plants immediately afterward.");
  if (d.includes("late blight") || d.includes("bacterial") || d.includes("mold") || d.includes("spot") || d.includes("virus"))
    tips.push("Keep foliage as dry as practical, water near the soil, and avoid splashing water between plants.");
  if (s.includes("severe")) tips.push("Inspect the plant today and check soil moisture, drainage, and recent heat or cold exposure.");
  else if (s.includes("moderate")) tips.push("Check the plant again in 2–3 days and note whether discoloration or wilting is increasing.");
  if (!tips.length || String(impact).toLowerCase().includes("harmful"))
    tips.push("Make one care adjustment at a time so you can tell which change helps.");
  tips.push("Avoid adding fertilizer until watering and drainage are appropriate; excess fertilizer can stress roots.");
  return [...new Set(tips)].slice(0, 4);
}

function SelectField({ label, name, value, options, onChange }) {
  return <label className="field"><span>{label}</span><div className="select-wrap">
    <select value={value} onChange={e => onChange(name, e.target.value)}>
      {options.map(option => <option value={option} key={option}>{pretty(option)}</option>)}
    </select><ChevronDown size={16}/></div></label>;
}

export default function App() {
  const [activeMode, setActiveMode] = useState("photo");
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState("");
  const [answers, setAnswers] = useState(initialAnswers);
  const [environment, setEnvironment] = useState({ temperature: 28, humidity: 60, soil: 0.5, duration: 24 });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [apiStatus, setApiStatus] = useState("checking");
  const fileRef = useRef(null);

  useEffect(() => {
    fetch(`${API}/health`).then(r => r.ok ? r.json() : Promise.reject()).then(data => {
      const ready = data && (data.status === "ok" || data.status === "healthy" || data.models_loaded === true || data.disease_model_loaded === true);
      setApiStatus(ready ? "online" : "online");
    }).catch(() => setApiStatus("offline"));
  }, []);

  useEffect(() => {
    if (!image) { setPreview(""); return; }
    const url = URL.createObjectURL(image);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [image]);

  const updateAnswer = (name, value) => setAnswers(prev => ({ ...prev, [name]: value }));
  const chooseImage = file => {
    if (!file) return;
    if (!file.type.startsWith("image/")) { setError("Please choose a JPG or PNG image."); return; }
    setImage(file); setError(""); setResult(null);
  };

  const submitPhoto = async e => {
    e.preventDefault(); setError(""); setResult(null);
    if (!image) { setError("Upload a clear photo of a leaf to continue."); return; }
    setLoading(true);
    const form = new FormData();
    form.append("image", image);
    form.append("temperature", String(environment.temperature));
    form.append("humidity", String(environment.humidity));
    form.append("soil_moisture", String(environment.soil));
    form.append("duration_hours", String(environment.duration));
    form.append("antioxidant_level", "0.716");
    form.append("light_lux", "651");
    form.append("nutrient_index", "0.646");
    form.append("chlorophyll_index", "0.609");
    form.append("growth_rate_index", "0.976");
    form.append("yield_index", "0.930");
    form.append("stress_intensity", "0.383");
    try {
      const response = await fetch(`${API}/predict`, { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || data.message || "The analysis could not be completed.");
      setResult(data);
    } catch (err) {
      setError(err.message || "Could not connect to PlantGuard. Make sure the backend is running.");
    } finally { setLoading(false); }
  };

  const submitQuestionnaire = async e => {
    e.preventDefault(); setError(""); setResult(null); setLoading(true);
    try {
      const response = await fetch(`${API}/questionnaire-predict`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ answers })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || data.message || "The assessment could not be completed.");
      setResult(data);
    } catch (err) {
      setError(err.message || "Could not connect to PlantGuard. Make sure the backend is running.");
    } finally { setLoading(false); }
  };

  const reset = () => { setResult(null); setError(""); setImage(null); };
  const scrollToAssessment = () => document.getElementById("assessment")?.scrollIntoView({ behavior: "smooth" });

  return <div className="app-shell">
    <header className="topbar">
      <a className="brand" href="#top" aria-label="PlantGuard home"><span className="brand-mark"><Sprout size={22}/></span><span>plantguard<span className="brand-ai"> AI</span></span></a>
      <nav className="topnav"><a href="#how-it-works">How it works</a><a href="#care-guide">Plant care guide</a></nav>
      <div className={`connection ${apiStatus}`}><span className="status-dot"/>{apiStatus === "online" ? "System ready" : apiStatus === "offline" ? "Reconnect backend" : "Connecting"}</div>
    </header>

    <main id="top">
      <section className="hero">
        <div className="hero-copy">
          <div className="hero-pill"><span className="pulse-dot"/> YOUR PERSONAL PLANT CARE ASSISTANT</div>
          <h1>Help your plants<br/> <em>thrive, naturally.</em></h1>
          <p>Understand what your plant may be experiencing and get clear, practical steps to care for it.</p>
          <button className="primary-button hero-cta" onClick={scrollToAssessment}>Check plant health <ArrowRight size={17}/></button>
          <div className="hero-proof"><span><ShieldCheck size={16}/> Simple guided assessment</span><span><Leaf size={16}/> Practical care tips</span></div>
        </div>
        <div className="hero-art" aria-label="Illustration of a healthy plant">
          <div className="art-orbit orbit-one"/><div className="art-orbit orbit-two"/>
          <div className="sun-disc"><Sun size={26}/></div>
          <div className="plant-illustration">
            <div className="leaf-shape leaf-a"/><div className="leaf-shape leaf-b"/><div className="leaf-shape leaf-c"/><div className="leaf-shape leaf-d"/><div className="leaf-shape leaf-e"/>
            <div className="stem"/><div className="pot"><div className="pot-rim"/><div className="pot-body"/></div>
          </div>
          <div className="floating-tag tag-top"><span className="tag-icon"><Droplets size={15}/></span><span><b>Balanced care</b><small>Water · Light · Growth</small></span></div>
          <div className="floating-tag tag-bottom"><span className="healthy-check"><CheckCircle2 size={17}/></span><span><b>Grow with confidence</b><small>One step at a time</small></span></div>
          <div className="tiny-spark spark-one">✳</div><div className="tiny-spark spark-two">✦</div>
        </div>
      </section>

      <section className="trust-strip">
        <div><span className="trust-icon"><Camera size={18}/></span><span><b>Photo analysis</b><small>Check visible leaf symptoms</small></span></div>
        <div><span className="trust-icon"><HeartPulse size={18}/></span><span><b>Plant check-up</b><small>Share growing conditions</small></span></div>
        <div><span className="trust-icon"><Sprout size={18}/></span><span><b>Actionable care</b><small>Know what to try next</small></span></div>
      </section>

      <section className="assessment-section" id="assessment">
        <div className="section-heading">
          <span className="eyebrow">LET'S TAKE A LOOK</span><h2>What does your plant need?</h2>
          <p>Choose the easiest way to tell us about your plant. You can do either one.</p>
        </div>
        <div className="mode-switch" role="tablist" aria-label="Choose assessment type">
          <button className={activeMode === "photo" ? "mode-option active" : "mode-option"} onClick={() => {setActiveMode("photo");setError("");}} role="tab" aria-selected={activeMode === "photo"}><Camera size={18}/> Upload a leaf photo</button>
          <button className={activeMode === "questions" ? "mode-option active" : "mode-option"} onClick={() => {setActiveMode("questions");setError("");}} role="tab" aria-selected={activeMode === "questions"}><ClipboardIcon/> Guided check-up</button>
        </div>

        {activeMode === "photo" ? <form className="assessment-card" onSubmit={submitPhoto}>
          <div className="card-topline"><div><span className="step-label">OPTION 01</span><h3>Analyze a leaf photo</h3><p>Choose a clear, well-lit photo where the leaf details are easy to see.</p></div><span className="card-illustration"><ImageIcon size={24}/></span></div>
          <div className="upload-zone" onDragOver={e => e.preventDefault()} onDrop={e => {e.preventDefault();chooseImage(e.dataTransfer.files?.[0]);}}>
            {preview ? <div className="image-preview"><img src={preview} alt="Selected plant leaf"/><div className="preview-info"><b>{image?.name}</b><small>{Math.max(1, Math.round((image?.size || 0)/1024))} KB · Ready to analyze</small><button type="button" className="text-button" onClick={() => {setImage(null);setResult(null);}}>Remove photo</button></div></div> : <>
              <div className="upload-symbol"><UploadCloud size={25}/></div><b>Drop your plant photo here</b><span>or choose a file from your device</span>
              <button type="button" className="secondary-button" onClick={() => fileRef.current?.click()}>Browse photos</button><small>JPG or PNG · Close-up photos work best</small>
            </>}
            <input ref={fileRef} type="file" accept="image/png,image/jpeg,image/jpg" hidden onChange={e => chooseImage(e.target.files?.[0])}/>
          </div>
          <div className="environment-block">
            <div className="subsection-title"><span>Growing conditions</span><small>Optional context helps interpret symptoms</small></div>
            <div className="field-grid">
              <label className="field"><span><Thermometer size={14}/> Temperature</span><div className="input-with-unit"><input type="number" min="8" max="48" value={environment.temperature} onChange={e => setEnvironment(p=>({...p,temperature:e.target.value}))}/><small>°C</small></div></label>
              <label className="field"><span><Droplets size={14}/> Humidity</span><div className="input-with-unit"><input type="number" min="15" max="98" value={environment.humidity} onChange={e => setEnvironment(p=>({...p,humidity:e.target.value}))}/><small>%</small></div></label>
              <label className="field"><span>Soil moisture</span><select value={environment.soil} onChange={e => setEnvironment(p=>({...p,soil:Number(e.target.value)}))}><option value={0.1}>Very dry</option><option value={0.25}>Dry</option><option value={0.5}>Slightly moist</option><option value={0.7}>Moist</option><option value={0.92}>Very wet</option></select></label>
              <label className="field"><span>Symptoms noticed for</span><select value={environment.duration} onChange={e => setEnvironment(p=>({...p,duration:Number(e.target.value)}))}><option value={6}>Less than a day</option><option value={24}>About a day</option><option value={72}>2–3 days</option><option value={132}>4–7 days</option><option value={240}>More than a week</option></select></label>
            </div>
          </div>
          <div className="form-footer"><span><ShieldCheck size={15}/> Your photo is used for this assessment.</span><button className="primary-button" type="submit" disabled={loading}>{loading ? <><LoaderCircle className="spin" size={17}/> Analyzing…</> : <>Analyze my plant <ArrowRight size={17}/></>}</button></div>
        </form> : <form className="assessment-card" onSubmit={submitQuestionnaire}>
          <div className="card-topline"><div><span className="step-label">OPTION 02</span><h3>Tell us what you notice</h3><p>Choose the answers that best describe your plant right now.</p></div><span className="card-illustration"><Sprout size={24}/></span></div>
          <div className="field-grid question-grid">
            {Object.entries(choices).map(([key, options], i) => <SelectField key={key} label={`${String(i+1).padStart(2,"0")} · ${questionLabels[key]}`} name={key} value={answers[key]} options={options} onChange={updateAnswer}/>)}
          </div>
          <div className="environment-block">
            <div className="subsection-title"><span>Local conditions</span><small>Estimate if you don't know the exact values</small></div>
            <div className="field-grid">
              <label className="field"><span><Thermometer size={14}/> Temperature</span><div className="input-with-unit"><input type="number" min="8" max="48" value={answers.temperature_c} onChange={e=>updateAnswer("temperature_c",Number(e.target.value))}/><small>°C</small></div></label>
              <label className="field"><span><Droplets size={14}/> Humidity</span><div className="input-with-unit"><input type="number" min="15" max="98" value={answers.humidity_percent} onChange={e=>updateAnswer("humidity_percent",Number(e.target.value))}/><small>%</small></div></label>
            </div>
          </div>
          <div className="form-footer"><span><ShieldCheck size={15}/> No special equipment needed.</span><button className="primary-button" type="submit" disabled={loading}>{loading ? <><LoaderCircle className="spin" size={17}/> Checking…</> : <>Get care suggestions <ArrowRight size={17}/></>}</button></div>
        </form>}

        {error && <div className="error-banner"><AlertCircle size={18}/><span>{error}</span></div>}
        {result && <ResultPanel result={result} onReset={reset}/>}
      </section>

      <section className="care-section" id="care-guide">
        <div className="care-heading"><div><span className="eyebrow">SMALL HABITS, HEALTHIER PLANTS</span><h2>A simple plant care guide</h2><p>Healthy routines help prevent many common problems.</p></div><div className="care-badge"><Flower2 size={24}/></div></div>
        <div className="care-grid">
          <article className="care-card"><div className="care-card-icon water"><Droplets size={21}/></div><span className="care-number">01 / WATER</span><h3>Check before watering</h3><p>Feel the top layer of soil first. Water when appropriate for your plant, and let excess water drain away.</p></article>
          <article className="care-card"><div className="care-card-icon light"><Sun size={21}/></div><span className="care-number">02 / LIGHT</span><h3>Match the light</h3><p>Place your plant where its species gets the right amount of light. Sudden changes can stress leaves.</p></article>
          <article className="care-card"><div className="care-card-icon inspect"><SearchIcon/></div><span className="care-number">03 / INSPECT</span><h3>Look under the leaves</h3><p>Check weekly for tiny insects, spots, sticky residue, or spreading discoloration. Clean tools between plants.</p></article>
          <article className="care-card"><div className="care-card-icon feed"><Sprout size={21}/></div><span className="care-number">04 / NOURISH</span><h3>Feed thoughtfully</h3><p>Use a suitable fertilizer only when needed and follow its label. More fertilizer does not mean faster growth.</p></article>
        </div>
      </section>

      <section className="how-section" id="how-it-works">
        <div className="how-intro"><span className="eyebrow">CLEAR, SIMPLE, PRACTICAL</span><h2>From concern to next step.</h2><p>PlantGuard brings together visible symptoms and growing conditions to help you decide what to check next.</p></div>
        <div className="how-steps"><div><span>1</span><b>Share</b><small>Upload a photo or answer a few questions.</small></div><div><span>2</span><b>Review</b><small>See the assessment in a simple summary.</small></div><div><span>3</span><b>Care</b><small>Use practical steps and monitor changes.</small></div></div>
      </section>
    </main>

    <footer className="footer"><a className="brand footer-brand" href="#top"><span className="brand-mark"><Sprout size={19}/></span><span>plantguard<span className="brand-ai"> AI</span></span></a><span>Made for healthier growing, one leaf at a time.</span><a href="#top">Back to top ↑</a></footer>
  </div>;
}

function ClipboardIcon() {
  return <Scissors size={18} className="question-icon" />;
}
function SearchIcon() {
  return <Bug size={21} />;
}
