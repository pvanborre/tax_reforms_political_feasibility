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
gen total_income = foyer_income - pens_alim_versee

* --- one row per foyer ---
duplicates drop ident19, force

* --- weighted median window (p45-p55) ---
_pctile total_income [iw=wprm], p(45 55)
ereturn list   // or: scalar p45 = r(r1); scalar p55 = r(r2)
keep if inrange(total_income, r(r1), r(r2))

* --- capital share around the median ---
gen capital_share = capital_income / total_income
gen rvcm_share    = rvcm / total_income
sum capital_share rvcm_share [iw=wprm], detail




