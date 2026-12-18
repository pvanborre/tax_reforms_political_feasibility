use fpr_indiv_2019, clear

merge m:1 ident19 using fpr_menage_2019   
drop if _merge != 3
drop _merge 

merge m:1 ident19 using fpr_mrf19e19t4       
drop if _merge != 3
drop _merge 

gen capital_income = rev_valeurs_mobilieres_bruts + rev_fonciers_bruts + rev_financier_prelev_lib_imputes
gen rvcm = rev_valeurs_mobilieres_bruts

egen foyer_income = rowtotal(rev_etranger rev_financier_prelev_lib_imputes rev_fonciers_bruts rev_valeurs_mobilieres_bruts salaires chomage retraites pens_invalidite pens_alim_recue RAG RIC RNC) 
egen benefits = rowtotal(prest_logement gj PPA prest_fam_petite_enfance prest_fam_autres prest_precarite_RSA prest_precarite_hand prest_precarite_vieil)
gen total_income_without_benefits = foyer_income - pens_alim_versee
gen total_income = total_income_without_benefits + benefits
* I included the benefits here for total_income, and I checked both results : share is 4.7% w/o benefits, 4.5% with 

* --- one row per foyer ---
duplicates drop ident19, force

* --- weighted median window (p45-p55) ---
_pctile total_income [pw=wprm], p(45 55)
scalar p45 = r(r1)
scalar p55 = r(r2)
keep if inrange(total_income, p45, p55)

* --- capital share around the median ---
gen capital_share = capital_income / total_income
gen rvcm_share    = rvcm / total_income
mean capital_share rvcm_share [pw=wprm]




