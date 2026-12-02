let trendChart=null;
function riskColor(s){return s<35?"#3ddc84":s<65?"#f5a524":"#f0506e"}
function labelFor(k){return{pm25:"PM2.5",no2:"NO2",co:"CO",energy_demand_kwh:"Energy"}[k]||k}
function unitFor(k){return{pm25:"ug/m3",no2:"ug/m3",co:"mg/m3",energy_demand_kwh:"kWh"}[k]||""}

function renderGrid(cells){
  const g=document.getElementById("cityGrid");g.innerHTML="";
  cells.sort((a,b)=>a.row-b.row||a.col-b.col);
  cells.forEach(cell=>{
    const d=document.createElement("div");d.className="cell";
    d.style.background=riskColor(cell.risk_score);
    d.innerHTML=`<span>${cell.risk_score}</span>
      <div class="tip"><strong>${cell.zone_type}</strong> (${cell.cell_id})<br>
        PM2.5:${cell.pm25} &nbsp; NO2:${cell.no2}<br>
        CO:${cell.co} &nbsp; Temp:${cell.temperature}C<br>
        Energy:${cell.energy_demand_kwh}kWh<br>
        FM signal:${cell.embedding_norm}</div>`;
    g.appendChild(d);
  });
}

function renderAlerts(alerts){
  const list=document.getElementById("alertList");
  document.getElementById("alertCount").textContent=`${alerts.length} active`;
  if(!alerts.length){list.innerHTML='<li class="empty">No threshold breaches detected.</li>';return;}
  list.innerHTML=alerts.map(a=>`
    <li class="alert-item">
      <strong>${labelFor(a.metric)}</strong> = ${a.value} ${unitFor(a.metric)}
      <span style="color:#f0506e"> (limit:${a.threshold})</span>
      <div class="meta">Zone:${a.zone_type} &nbsp;&middot;&nbsp; Cell:${a.cell_id}</div>
    </li>`).join("");
}

function renderForecast(data){
  const fg=document.getElementById("forecastGrid");fg.innerHTML="";
  data.horizons.forEach(h=>{
    const card=document.createElement("div");card.className="forecast-card";
    const rows=data.targets.map(t=>{
      const r=data.results[h][t];
      return `<div class="forecast-row"><span>${labelFor(t)}</span>
        <span>${r.city_avg} <span style="font-size:11px">${unitFor(t)}</span></span></div>`;
    }).join("");
    card.innerHTML=`<h3>${h} Forecast</h3>${rows}`;
    fg.appendChild(card);
  });
}

function renderTrend(hist){
  const ctx=document.getElementById("trendChart");
  if(trendChart)trendChart.destroy();
  trendChart=new Chart(ctx,{type:"line",
    data:{labels:hist.timestamps.map(t=>t.slice(5,16).replace("T"," ")),
      datasets:[
        {label:"PM2.5",data:hist.pm25,borderColor:"#f0506e",pointRadius:0,tension:.4,borderWidth:1.8},
        {label:"NO2",data:hist.no2,borderColor:"#f5a524",pointRadius:0,tension:.4,borderWidth:1.8},
        {label:"Energy(kWh)",data:hist.energy_demand_kwh,borderColor:"#2dd4bf",
         pointRadius:0,tension:.4,borderWidth:1.8,yAxisID:"y2"},
      ]},
    options:{responsive:true,plugins:{legend:{labels:{color:"#8da0bb",font:{size:11},boxWidth:12}}},
      scales:{x:{ticks:{color:"#8da0bb",maxTicksLimit:12,font:{size:10}},grid:{color:"#1f2f47"}},
              y:{ticks:{color:"#8da0bb",font:{size:10}},grid:{color:"#1f2f47"}},
              y2:{position:"right",ticks:{color:"#2dd4bf",font:{size:10}},grid:{display:false}}}}});
}

async function loadTwinState(){
  const d=await(await fetch("/api/twin_state")).json();
  renderGrid(d.cells);renderAlerts(d.alerts);
  document.getElementById("syncTime").textContent=(d.timestamp||"--").slice(0,16).replace("T"," ");
}

async function loadForecast(pm=0,en=0){
  const d=await(await fetch(`/api/forecast?pm25_cut=${pm}&energy_cut=${en}`)).json();
  renderForecast(d);
  const note=document.getElementById("policyNote");
  if(pm>0||en>0){
    note.textContent=`Policy active: ${pm}% emission cut + ${en}% energy reduction. Forecast reflects projected improvement.`;
    note.style.color="#2dd4bf";
  } else {
    note.textContent="Adjust sliders to simulate a policy scenario and see projected effect on 24h forecasts.";
    note.style.color="#8da0bb";
  }
}

async function loadHistory(){
  const d=await(await fetch("/api/history")).json();
  renderTrend(d);
}

// ---------------------------------------------------------------------
// Live validation panel: pulls a genuinely live Open-Meteo `current=`
// reading and checks it against whatever forecast was made for this
// moment earlier. On-demand (button-triggered) by design, not a
// background poller -- simplest and most predictable for a live demo.
// ---------------------------------------------------------------------
function renderLive(d){
  const statsEl = document.getElementById("liveStats");
  const tableBody = document.getElementById("liveMatchBody");
  const metaEl = document.getElementById("liveMeta");

  if(!d.ok){
    statsEl.innerHTML = `<div class="live-stat" style="grid-column:1/-1"><div class="lbl">Live fetch</div><div class="val" style="color:#f0506e">Failed</div></div>`;
    metaEl.textContent = d.error + (d.hint ? " " + d.hint : "");
    tableBody.innerHTML = "";
    return;
  }

  const live = d.live;
  const fields = [["pm25","PM2.5"],["no2","NO2"],["co","CO"],["temperature","Temp"]];
  statsEl.innerHTML = fields.map(([k,label])=>`
    <div class="live-stat">
      <div class="lbl">${label} (live)</div>
      <div class="val">${live[k] ?? "--"} ${k==="temperature"?"C":unitFor(k)}</div>
    </div>`).join("");

  if(d.new_matches && d.new_matches.length){
    tableBody.innerHTML = d.new_matches.map(m=>`
      <tr>
        <td>${m.horizon}</td><td>${labelFor(m.target)}</td>
        <td>${m.predicted}</td><td>${m.actual}</td>
        <td style="color:${m.abs_error < m.actual*0.15 ? '#3ddc84' : '#f5a524'}">${m.abs_error}</td>
      </tr>`).join("");
  } else {
    tableBody.innerHTML = `<tr><td colspan="5" class="empty">No forecast's target time has arrived yet for comparison -- check back after an hour has passed since a forecast was generated.</td></tr>`;
  }

  let maeLines = [];
  for(const h in (d.rolling_live_mae||{})){
    for(const t in d.rolling_live_mae[h]){
      const r = d.rolling_live_mae[h][t];
      maeLines.push(`${h} ${labelFor(t)}: live MAE ${r.live_mae} (n=${r.n_comparisons})`);
    }
  }
  metaEl.textContent = maeLines.length
    ? "Rolling live accuracy -- " + maeLines.join(" | ")
    : "No comparisons logged yet. Live MAE builds up as forecasts you generate are later checked against real readings.";
}

async function checkLive(){
  const btn = document.getElementById("checkLive");
  btn.disabled = true; btn.textContent = "Checking...";
  try{
    const d = await (await fetch("/api/live_validate")).json();
    renderLive(d);
  } finally {
    btn.disabled = false; btn.textContent = "Check Live Data Now";
  }
}

document.getElementById("pm25Cut").addEventListener("input",function(){
  document.getElementById("pm25CutVal").textContent=this.value+"%";
});
document.getElementById("energyCut").addEventListener("input",function(){
  document.getElementById("energyCutVal").textContent=this.value+"%";
});
document.getElementById("runPolicy").addEventListener("click",()=>{
  loadForecast(document.getElementById("pm25Cut").value,
               document.getElementById("energyCut").value);
});
document.getElementById("checkLive").addEventListener("click", checkLive);

(async()=>{await Promise.all([loadTwinState(),loadForecast(),loadHistory()]);})();
