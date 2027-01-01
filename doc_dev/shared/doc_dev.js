/* lang-toggle:begin */
(function(){
  var K="scimba-doc-lang",d=document.documentElement,l="en";
  try{l=localStorage.getItem(K)==="fr"?"fr":"en"}catch(e){}
  function set(v,save){
    d.setAttribute("data-lang",v);d.setAttribute("lang",v);
    var m=document.querySelector('meta[name="title-fr"]');
    if(!document.querySelector("title[data-en]")){var t=document.querySelector("title");if(t)t.setAttribute("data-en",t.textContent)}
    var t=document.querySelector("title");
    if(t)t.textContent=(v==="fr"&&m)?m.content:t.getAttribute("data-en");
    var b=document.querySelectorAll(".langsw button");
    for(var i=0;i<b.length;i++)b[i].setAttribute("aria-pressed",b[i].getAttribute("data-set-lang")===v?"true":"false");
    if(save){try{localStorage.setItem(K,v)}catch(e){}}
  }
  set(l,false);
  document.addEventListener("DOMContentLoaded",function(){set(l,false)});
  document.addEventListener("click",function(e){
    var b=e.target.closest&&e.target.closest("[data-set-lang]");
    if(b){l=b.getAttribute("data-set-lang");set(l,true)}
  });
  window.addEventListener("storage",function(e){if(e.key===K){l=e.newValue==="fr"?"fr":"en";set(l,false)}});
})();
/* lang-toggle:end */
