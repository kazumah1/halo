"use strict";
const get=id=>document.getElementById(id);
const names={base:"Base",base_demo:"Base + example",parser:"Parser",varied:"Tuned"};
const edits={direction:"Direction",measure:"Feature",count:"Minimum",site:"Electrodes"};
const keys=Object.keys(rows).filter(k=>k.endsWith("-0")).map(k=>k.slice(0,-2));
let arm="varied";
function show(){
 const current=rows[get("pair").value+"-"+get("question").value];
 const trial=Number(get("seed").value);
 get("prompt-text").textContent=current.q;
 get("labels").textContent=current.inventory;
 get("reference").textContent=current.reference;
 get("arms").replaceChildren();
 for(const [key,title] of Object.entries(names)){
   const response=current.rows.find(([who,i])=>who===key&&(i===trial||who==="parser"));
   const button=document.createElement("button");
   button.type="button";
   const status=document.createElement("strong");
   status.textContent=response[3]?"Pass":response[2]?"Miss":"Abstained";
   button.append(title,status);
   button.setAttribute("aria-pressed",String(key===arm));
   button.onclick=()=>{arm=key;show();get("arms").querySelector('[aria-pressed=true]').focus()};
   if(key===arm){
     get("sql").textContent=response[2]||"No query supplied.";
     get("caption").textContent=title+" · "+status.textContent;
   }
   get("arms").append(button);
 }
}
keys.forEach((key,i)=>get("pair").add(new Option(String(i+1).padStart(2,"0")+" · "+edits[rows[key+"-0"].edit],key)));
for(const id of ["pair","question","seed"])get(id).onchange=show;
get("jump").onclick=()=>{
 arm="varied";
 get("pair").value="revision-06";get("question").value="0";get("seed").value="1";show();
 get("viewer").scrollIntoView({block:"start"});
};
get("pair").value="replica-00";
show();
