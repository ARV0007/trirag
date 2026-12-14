# Day 4 smoke test (real models, real API)

## 1. Nameplate read by Gemini vision

```
{
 "manufacturer": "DEMO MOTOR CO.",
 "model": "DM-90L",
 "power_kw": 1.5,
 "power_hp": 2,
 "rpm": 1797,
 "voltage": "230/460 V",
 "frequency_hz": 60,
 "bearing_de": "6205-2RS",
 "bearing_nde": "6203-2RS"
}
```

## 2. Hindi voice note transcribed on-device

```
{
 "spoken": "मोटर से घर्र घर्र की आवाज़ आ रही है और बेयरिंग गरम हो रहा है",
 "heard": {
  "text": "मोटर से घर घर की आवाज आ रही है और बेयरिंग गरम हो रहा है।",
  "language": "hi"
 }
}
```

## 3. API conversation (voice + nameplate + vibration upload)

```
TriRAG: क्या मोटर VFD / इन्वर्टर ड्राइव से चलती है?

Technician: नहीं, VFD नहीं है

TriRAG: क्या हाल ही में मोटर या कपलिंग को हटाया, ठीक किया या दोबारा अलाइन किया गया था?

Technician: छह महीने से ग्रीसिंग नहीं हुई

TriRAG: मोटर में 'inner_race' का defect है, जिसका मुख्य कारण 'Inadequate lubrication' (grease की कमी या गलत grease) हो सकता है [skf_bearing_damage p.64]। सबसे पहले मोटर को तुरंत बंद करें [weg_motor_iom p.37]। इसके बाद ये कदम उठाएं: 1. निर्दिष्ट grease और मात्रा के साथ relubricate करें [skf_bearing_damage p.64]। 2. यदि raceway क्षतिग्रस्त है, तो bearing बदलें [skf_bearing_damage p.64]। 3. यदि समस्या बनी रहती है, तो alignment चेक करें [pump_om_guyer p.28]। सुरक्षा नोट: मोटर गरम होने पर उसे तुरंत बंद कर दें और inspection के दौरान सावधानी बरतें [weg_motor_iom p.37]।
```

## 3b. Verdict and belief

```
{
 "verdict": {
  "label": "inner_race",
  "certainty": "strong",
  "explain": "Envelope spectrum shows energy at the inner race frequency (BPFI = 162.2 Hz): 1x BPFI at 160.0 Hz (40.7x noise), 2x BPFI at 320.0 Hz (14.6x noise), 3x BPFI at 480.0 Hz (2.2x noise).",
  "defect_frequencies": {
   "BPFO": 107.36,
   "BPFI": 162.19,
   "BSF": 141.17,
   "FTF": 11.93
  },
  "ml_probs": {
   "ball": 0.044,
   "inner_race": 0.944,
   "normal": 0.0,
   "outer_race": 0.012
  },
  "bearing": "6205-2RS JEM SKF"
 },
 "belief": {
  "Inadequate lubrication (wrong grease, too little, overdue relubrication)": 0.498,
  "Misalignment between motor and driven machine (edge loading)": 0.166,
  "Contamination: dirt or particles entering through damaged or missing seals": 0.166,
  "Overload or shock load (including faulty mounting with hammer blows)": 0.124,
  "Electric current passing through the bearing (inverter / VFD drives, poor earthing)": 0.005,
  "Vibration at standstill (machine idle near other running machines or during transport)": 0.041
 },
 "trace": [
  "language=hi; query_en='motor bearing overheating and abnormal noise troubleshooting'",
  "vibration verdict: inner_race (strong); physics: Envelope spectrum shows energy at the inner race frequency (BPFI = 162.2 Hz): 1x BPFI at 160.0 Hz (40.7x noise), 2x BPFI at 320.0 Hz (14.6x noise), 3x BPFI at 480.0 Hz (2.2x noise). ML vote: inner_race 94%, ball 4%, outer_race 1%, normal 0%",
  "graph: 6 candidate causes, entropy 2.41 bits",
  "retrieved: weg_motor_iom p[44], weg_motor_iom p[46], weg_motor_iom p[37], pump_om_guyer p[47, 48], pump_om_guyer p[28]",
  "ask chk_vfd (highest information gain)",
  "reply 'नहीं, VFD नहीं है': points away from c_current; top cause now c_lubrication 33%",
  "ask chk_alignment (highest information gain)",
  "reply 'छह महीने से ग्रीसिंग नहीं हुई': points to c_lubrication (volunteered); top cause now c_lubrication 50%",
  "answer written; citations kept 6, removed 0"
 ]
}
```

## 4. Live stream (outer race, file 131)

```
{
 "seconds": 10,
 "alert": {
  "t": 2,
  "label": "outer_race",
  "scores": {
   "outer_race": 3.742,
   "inner_race": 1.468,
   "ball": 0.583
  },
  "streak": 3,
  "alert": true,
  "message": "outer_race confirmed for 3 s: Envelope spectrum shows energy at the outer race frequency (BPFO = 105.9 Hz): 1x BPFO at 106.0 Hz (48.4x noise), 2x BPFO at 213.0 Hz (37.9x noise), 3x BPFO at 319.0 Hz (35.0x noise)."
 }
}
```

## 5. Work order

```
{
 "id": 2,
 "created": 1797171888.8976488,
 "status": "draft",
 "machine": "induction_motor",
 "fault": "inner_race",
 "cause": "Inadequate lubrication (wrong grease, too little, overdue relubrication)",
 "steps": [
  "Relubricate with the specified grease and quantity at the specified interval; replace the bearing if the raceway is already damaged"
 ],
 "parts": [
  "6205-2RS"
 ],
 "priority": "high",
 "sources": [
  "skf_bearing_damage p.64"
 ]
}
```

## 6. MCP tools

```
[
 "diagnose_vibration",
 "search_manuals",
 "explain_fault",
 "ask_trirag",
 "reply_trirag",
 "create_work_order"
]
```
