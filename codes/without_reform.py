import numpy
import pandas

import click

from openfisca_core.simulation_builder import SimulationBuilder
from openfisca_core.reforms import Reform
from openfisca_core import periods
from openfisca_france import FranceTaxBenefitSystem

pandas.options.display.max_columns = None


# First, we update the value of some parameters (which were null, and some formulas required their values, so we set them to 0).
def modify_parameters(parameters):
    reform_period = periods.period("2003")
    parameters.impot_revenu.calcul_reductions_impots.divers.intemp.max.update(period = reform_period, value = 0)
    parameters.impot_revenu.calcul_reductions_impots.divers.intemp.pac.update(period = reform_period, value = 0)
    parameters.impot_revenu.calcul_reductions_impots.divers.interets_emprunt_reprise_societe.plafond.update(period = reform_period, value = 0)
    parameters.impot_revenu.calcul_reductions_impots.divers.interets_emprunt_reprise_societe.taux.update(period = reform_period, value = 0)
    return parameters


class modify_parameters_2003(Reform):
    name = "we apply the parameters modification for year 2003"
    def apply(self):
        self.modify_parameters(modifier_function = modify_parameters)




def initialize_simulation(tax_benefit_system, data_people):
    """
    Declares all 4 types of OpenFisca : individuals, households, families, foyer_fiscaux
    see https://openfisca.org/doc/simulate/run-simulation.html (part run simulation on data)
    """

    sb = SimulationBuilder()
    sb.create_entities(tax_benefit_system)

    # id are variables idmen (household), idfoy (foyer fiscal), idfam (family)
    # roles within these entities : quimen, quifoy et quifam 

    # individuals
    sb.declare_person_entity('individu', data_people.noindiv)

    # households 
    build_entity(data_people, sb, nom_entite = "menage", nom_entite_pluriel = "menages", id_entite = "idmen", id_entite_join = "idmen_original",
                   role_entite = "quimen", nom_role_0 = "personne_de_reference", nom_role_1 = "conjoint", nom_role_2 = "enfant")
    
    # foyers fiscaux
    build_entity(data_people, sb, nom_entite = "foyer_fiscal", nom_entite_pluriel = "foyers fiscaux", id_entite = "idfoy", id_entite_join = "idfoy",
                   role_entite = "quifoy", nom_role_0 = "declarant_principal", nom_role_1 = "conjoint", nom_role_2 = "personne_a_charge")
    
    # families
    build_entity(data_people, sb, nom_entite = "famille", nom_entite_pluriel = "familles", id_entite = "idfam", id_entite_join = "idfam",
                   role_entite = "quifam", nom_role_0 = "demandeur", nom_role_1 = "conjoint", nom_role_2 = "enfant")

    simulation = sb.build(tax_benefit_system)
    return simulation


def build_entity(data_persons, sb, nom_entite, nom_entite_pluriel, id_entite, id_entite_join, role_entite, nom_role_0, nom_role_1, nom_role_2):
    """
    Recodes roles within an entity and associates in the simulation everyone to its role
    """

    # requires the good number of entities : .unique()
    # otherwise OpenFisca believes that same number of entities (households, foyer fiscaux, families) than individuals 
    instance = sb.declare_entity(nom_entite, data_persons[id_entite].unique())

    print("nombre de " + nom_entite_pluriel, instance.count)
    print("rôles acceptés par OpenFisca pour les " + nom_entite_pluriel, instance.entity.flattened_roles)


    # join_with_persons function need as input a string array so we recode it 
    data_persons[role_entite] = numpy.select(
        [data_persons[role_entite] == 0, data_persons[role_entite] == 1, data_persons[role_entite] == 2],
        [nom_role_0, nom_role_1, nom_role_2],
        default="anomalie"  
    )

    # We associate every individual to its role in the entity 
    sb.join_with_persons(instance, data_persons[id_entite_join], data_persons[role_entite])

    # Check that roles are in the scope of the roles we expected  
    print("rôles de chacun dans son " + nom_entite, instance.members_role)
    assert("anomalie" not in instance.members_role)

    print("\n\n\n\n\n")





def deal_with_married_couples(data_people, earnings_variables):
    """
    The goal of this function is to perform equal split of earnings between couples (equal split couples)

    Here are the statut_marital values: (see https://github.com/openfisca/openfisca-france-data/blob/6f7af1a194baf07ab4cfacb6ce1d4e817d9913b8/openfisca_france_data/erfs_fpr/input_data_builder/step_03_variables_individuelles.py#L929 )
      1 - "Marié",
      2 - "Célibataire",
      3 - "Divorcé",
      4 - "Veuf"
    """

    married_df = data_people[data_people['statut_marital'] == 1]
    married_mean_df = married_df.groupby('idfoy')[earnings_variables].mean().reset_index()

    # we created new columns that are means among foyer fiscaux : these new columns take the same name as the old one
    # the old columns take the suffix oldvalues and we drop them at the end 
    married_augmented_df = pandas.merge(married_mean_df, married_df, on='idfoy', suffixes=('', '_oldvalues'))
    columns_to_drop = married_augmented_df.filter(like='_oldvalues').columns
    married_augmented_df.drop(columns=columns_to_drop, inplace=True)

    # we combine information from this dataset to the dataset of single people (that we do not modify)
    single_df = data_people[data_people['statut_marital'] != 1]
    final_df = pandas.concat([single_df, married_augmented_df]).sort_values(by='idfoy')

    return final_df




@click.command()
@click.option('-y', '--erfs_year', default = None, type = int, required = True)
@click.option('-e', '--end_year', default = -1, type = int, required = True)
def simulate_without_reform(erfs_year = None, end_year = None):
    """
    erfs_year is the ERFS (dataset) year : it provides information about individuals of year erfs_year : earnings they had during this year.
    The French tax and transfers system is organized such that earnings of the year erfs_year are taxed according to the tax transfer formula of the year erfs_year + 1.
    We want to build a panel structure across 2 years, that is considering same individuals of the ERFS erfs_year the following year erfs_year+1. 
    To do so we construct artificial earnings that are the original earnings inflated. These earnings are taxed according to formulas for the year erfs_year +2. 
    """
    if end_year == -1:
        end_year = erfs_year + 1 #reform phased over 2 years only
    print("Years under consideration", erfs_year, end_year) 

    # load individuals and households data and combine the two datasets  
    filename = "../data/{}/openfisca_erfs_fpr_{}.h5".format(erfs_year, erfs_year)
    data_people_brut = pandas.read_hdf(filename, key = "individu_{}".format(erfs_year))
    data_households_brut =  pandas.read_hdf(filename, key = "menage_{}".format(erfs_year))
    data_people = data_people_brut.merge(data_households_brut, right_index = True, left_on = "idmen", suffixes = ("", "_x"))

    # we have some data inconsistency of people that are married but no one in their foyer is married, or no one else is in their foyer (while married couple have to fill together, except if it's the 1st year they can still fill separately)
    # so 2 things : 
    # 1) for foyers with one person only, who is married, move its status from 1 to 2. (I suppose it's the first year and this person just married, so it's married in the civil life but not for tax filling)
    # 2) for foyers with declarant principal married but conjoint not married move the marital status of the conjoint to 1

    # married but alone in their foyer -> tax them as single
    # data_people["statut_marital_original"] = data_people["statut_marital"]
    # married_per_foyer = data_people[data_people["statut_marital"] == 1].groupby("idfoy").size()
    # alone_foyers = married_per_foyer[married_per_foyer == 1].index
    # mask_alone = data_people["idfoy"].isin(alone_foyers) & (data_people["statut_marital"] == 1)
    # print("married-alone individuals re-taxed as single:", mask_alone.sum())
    # data_people.loc[mask_alone, "statut_marital"] = 2

    # 1) single-person foyer whose only member is married -> treat as single
    foyer_size = data_people.groupby("idfoy")["idfoy"].transform("size")
    mask_single_married = (foyer_size == 1) & (data_people["statut_marital"] == 1)
    print("single married persons set to 2:", mask_single_married.sum())
    data_people.loc[mask_single_married, "statut_marital"] = 2

    foyer_size2 = data_people.groupby("idfoy")["idfoy"].transform("size")
    bad = data_people[(foyer_size2 == 1) & (data_people["statut_marital"] == 1)]
    print("single-person foyers still married (must be 0):", bad["idfoy"].nunique())
    if len(bad):
        print(bad[["idfoy", "noindiv", "statut_marital", "statut_marital_original", "age"]])

    # 2) declarant principal married but conjoint not married -> conjoint becomes married
    # is_declarant = data_people["quifoy"] == "declarant_principal"
    # is_conjoint = data_people["quifoy"] == "conjoint"
    # decl_statut = data_people.loc[is_declarant].set_index("idfoy")["statut_marital"]
    # conj_statut = data_people.loc[is_conjoint].set_index("idfoy")["statut_marital"]
    # foyers_to_fix = decl_statut[decl_statut == 1].index.intersection(conj_statut[conj_statut != 1].index)
    # mask_fix_conjoint = is_conjoint & data_people["idfoy"].isin(foyers_to_fix)
    # print("conjoints set to 1 (declarant married):", mask_fix_conjoint.sum())
    # data_people.loc[mask_fix_conjoint, "statut_marital"] = 1

    # decl = data_people.loc[data_people["quifoy"] == "declarant_principal", ["idfoy", "statut_marital"]]
    # decl = decl.rename(columns={"statut_marital": "decl_statut"}).drop_duplicates(subset="idfoy")
    # data_people = data_people.merge(decl, on="idfoy", how="left")
    # mask_fix_conjoint = (
    #     (data_people["quifoy"] == "conjoint")
    #     & (data_people["decl_statut"] == 1)
    #     & (data_people["statut_marital"] != 1)
    # )
    # print("rule 2 - conjoints set to 1:", mask_fix_conjoint.sum())
    # data_people.loc[mask_fix_conjoint, "statut_marital"] = 1
    # data_people = data_people.drop(columns=["decl_statut"])

    # 2) declarant principal married (1) and conjoint single (2) -> conjoint becomes 1
    # data_people["decl_statut"] = data_people["statut_marital"].where(data_people["quifoy"] == "declarant_principal")
    # data_people["decl_statut"] = data_people.groupby("idfoy")["decl_statut"].transform("first")
    # mask = (data_people["quifoy"] == "conjoint") & (data_people["decl_statut"] == 1) & (data_people["statut_marital"] == 2)
    # print("rule 2 - conjoints 2 -> 1:", mask.sum())
    # data_people.loc[mask, "statut_marital"] = 1
    # data_people = data_people.drop(columns=["decl_statut"])

    data_people["decl_statut"] = data_people["statut_marital"].where(data_people["quifoy"] == 0)
    data_people["decl_statut"] = data_people.groupby("idfoy")["decl_statut"].transform("first")
    mask = (data_people["quifoy"] == 1) & (data_people["decl_statut"] == 1) & (data_people["statut_marital"] == 2)
    print("rule 2 - conjoints 2 -> 1:", mask.sum())
    data_people.loc[mask, "statut_marital"] = 1
    remaining = data_people[(data_people["quifoy"] == 1) & (data_people["decl_statut"] == 1) & (data_people["statut_marital"] == 2)]
    print("remaining (decl=1, conj=2) foyers:", remaining["idfoy"].nunique())
    data_people = data_people.drop(columns=["decl_statut"])



    # remark : the idea in OpenFisca France-data is to say that individuals have the weight of their households (what is done in the left join above)
    # (but we work here at the indiviudal level so no need to construct a foyer fiscal weight)

    if erfs_year <= 2013: #there is no pensions_invalidite
        earnings_columns = ["chomage_brut", "pensions_alimentaires_percues", "rag", "retraite_brute",
            "ric", "rnc", "rpns_imposables", "salaire_de_base", "primes_fonction_publique", "traitement_indiciaire_brut"]

    else:
        earnings_columns = ["chomage_brut", "pensions_alimentaires_percues", "pensions_invalidite", "rag", "retraite_brute",
            "ric", "rnc", "rpns_imposables", "salaire_de_base", "primes_fonction_publique", "traitement_indiciaire_brut"]

    # perform equal split of earnings within couples 
    # useless for the tax computation (at the foyer fiscal level) but useful to compute total_earning...
    data_people = deal_with_married_couples(data_people, earnings_columns)

    print("People data")
    print(data_people, "\n\n\n\n\n")

    
    #####################################################
    ########### Simulation ##############################
    #####################################################
    if erfs_year <= 2003:
        tax_benefit_system = modify_parameters_2003(FranceTaxBenefitSystem())
    else:
        tax_benefit_system = FranceTaxBenefitSystem()

    simulation = initialize_simulation(tax_benefit_system, data_people)

    beginning_reform = str(erfs_year)
    end_reform = str(end_year)

    # only household information
    data_households = data_people.drop_duplicates(subset='idmen', keep='first')

    """
    Here we use the same simulation, that is the same people with same variables
    And we compute its tax for another year 
    so that we can deduce T_after_reform(y) - T_before_reform(y)

    The only thing we need to do is to change y to get y_hat (account for inflation) : T_after_reform(y_hat) - T_before_reform(y)
    """

    # data we can get from INSEE website https://www.insee.fr/fr/statistiques/serie/001763852
    # I took only December values 
    CPI = {'2002': 84.41, '2003': 85.76, '2004': 87.4, '2005': 88.82, '2006': 90.16, '2007': 92.44, '2008': 93.37, '2009': 94.14, '2010': 95.74, '2011': 98.04, '2012': 99.23, '2013': 99.87, '2014': 99.86, '2015': 100.04, '2016': 100.66, '2017': 101.76, '2018': 103.16, '2019': 104.39, '2020': 104.09}
    inflation_coeff = (CPI[end_reform]-CPI[beginning_reform])/CPI[beginning_reform]
    print("Inflation coefficient", inflation_coeff)



    for ma_variable in data_people.columns.tolist():
        if ma_variable not in ["idfam", "idfoy", "idmen", "noindiv", "quifam", "quifoy", "quimen", "wprm", "prest_precarite_hand",
                            "taux_csg_remplacement", "idmen_original", "idfoy_original", "idfam_original",
                            "idmen_original_x", "idfoy_original_x", "idfam_original_x", "weight_foyerfiscal", "prest_precarite_hand",
                            "idmen_x", "idfoy_x", "idfam_x", "statut_marital_original"]: #variables that cannot enter in a simulation (id, roles, weights...)
            
            if ma_variable not in ["loyer", "zone_apl", "statut_occupation_logement", "taxe_habitation", "logement_conventionne"]: # all variables at the individual level
                simulation.set_input(ma_variable, beginning_reform, numpy.array(data_people[ma_variable]))
                # important : the year is indeed beginning_reform and not str(int(beginning_reform) + 1) since OpenFisca works on earnings years
                # in French : années de "revenus imposables" et non pas année de taxation réelle des revenus ("année IR")

                if ma_variable not in earnings_columns: #variables where no need to account for inflation
                    simulation.set_input(ma_variable, end_reform, numpy.array(data_people[ma_variable])) 
                else: #here we account for inflation
                    simulation.set_input(ma_variable, end_reform, numpy.array(data_people[ma_variable])*(1+inflation_coeff))
                    # even when we have ETI values different from 0, we let this earning y1 = y0_hat (inflated)
                    # because with the ETI y1 = [1 - ETI*(tau1 - tau0)/(1-tau0)]y0 relies on tau1 (catch-22 otherwise)
                     

            else: # all variables at the household level
                simulation.set_input(ma_variable, beginning_reform, numpy.array(data_households[ma_variable]))
                simulation.set_input(ma_variable, end_reform, numpy.array(data_households[ma_variable]))
    
            
    total_taxes_before_reform = simulation.calculate('impot_revenu_restant_a_payer', beginning_reform)
    total_taxes_after_reform = simulation.calculate('impot_revenu_restant_a_payer', end_reform)
    marginal_tax_rate_before_reform = simulation.calculate('ir_taux_marginal', beginning_reform)
    marginal_tax_rate_after_reform = simulation.calculate('ir_taux_marginal', end_reform)
    rni_before = simulation.calculate('rni', beginning_reform)
    rni_after = simulation.calculate('rni', end_reform)
    rbg_before = simulation.calculate('rbg', beginning_reform)
    rbg_after = simulation.calculate('rbg', end_reform)

    average_tax_rate_before_reform_simulation = simulation.calculate('taux_moyen_imposition', beginning_reform)
    average_tax_rate_after_reform_simulation = simulation.calculate('taux_moyen_imposition', end_reform)
    # we don't use this average rate anymore since it divides the tax by the "net" income and then we multiply by the brut when doing t*y so inconsistency
    
    print("taxes before reform (foyer fiscal level)", total_taxes_before_reform)
    print("taxes after reform (foyer fiscal level)", total_taxes_after_reform)
    print("MTR before reform (foyer fiscal level)", marginal_tax_rate_before_reform)
    print("MTR after reform (foyer fiscal level)", marginal_tax_rate_after_reform)

    # capture unsplit foyer-level tax BEFORE the equal split below
    tax_foyer_before = -total_taxes_before_reform.copy()
    tax_foyer_after  = -total_taxes_after_reform.copy()

    # to deal with married couples we perform equal split of taxes, however we cannot split the rates 
    maries_ou_pacses = simulation.calculate('maries_ou_pacses', beginning_reform) # we take marital status before the reform, what if it changes during the reform ?
    total_taxes_before_reform[maries_ou_pacses] /= 2 #equal split between couples also of the tax 
    total_taxes_after_reform[maries_ou_pacses] /= 2
    
    tax_difference = -total_taxes_after_reform + total_taxes_before_reform #impot_revenu_restant_a_payer is negative in the model
    
    
    # the thing is that tax is computed at the foyer_fiscal level and we are working at the individual level
    # so to individualize we merge info to the individual level (same tax and tax rates for all individuals of a same foyer fiscal, coherent with equal split)
    # we store information at the foyer fiscal level
    data_foyerfiscaux = pandas.DataFrame()
    data_foyerfiscaux['idfoy'] = numpy.arange(len(tax_difference))
    data_foyerfiscaux['tax_difference'] = tax_difference
    data_foyerfiscaux['total_taxes_before_reform'] = -total_taxes_before_reform
    data_foyerfiscaux['total_taxes_after_reform'] = -total_taxes_after_reform
    #data_foyerfiscaux['average_tax_rate_before_reform'] = average_tax_rate_before_reform
    data_foyerfiscaux['marginal_tax_rate_before_reform'] = marginal_tax_rate_before_reform
    #data_foyerfiscaux['average_tax_rate_after_reform'] = average_tax_rate_after_reform
    data_foyerfiscaux['marginal_tax_rate_after_reform'] = marginal_tax_rate_after_reform

    # question : also compute from the simulation rni (revenu net imposable) since average_tax_rate = tax_liability/rni ? (answer : i don't think so since rni defined at the foyer fiscal level see https://github.com/openfisca/openfisca-france/blob/master/openfisca_france/model/prelevements_obligatoires/impot_revenu/ir.py line 1273)
    # we finally answer this question by removing the need for this average_tax_rate and building a new average_tax_rate manually

    # we add this foyer fiscal information to the individual level : 
    # need to discard children otherwise children considered as paying the taxes of their foyer fiscal
    data_people = pandas.merge(data_people, data_foyerfiscaux, on='idfoy', how = 'left')
    data_people = data_people[data_people["age"] >= 18]

    # tax is a foyer-level liability: only the declarant(s) carry it, dependents carry 0. 
    # because on the merge above each person in the foyer has T (where T is the foyer total tax) or T/2 if the status of this person is married (so normally these people_a_charge carry T, except maybe very few exceptions)
    # TODO think about it I'm not sure this is a good idea to add only these lines below, I think we should do something more general to assert that sum tax across foyer of data people = T (now is nT for foyer without married couples, is nT/2 for foyer with a married couple, minus what we just removed below)
    # and should be done outside this branch on the average tax rate actually
    # TODO outside this branch (I have a code ready for this, and in this branch I'll comment all this code not to mix topics) the general rule is: attribute T to the declarant principal (T/2 each to declarant + conjoint when maries_ou_pacses), and 0 to personne_a_charge:
    # est_a_charge = data_people["quifoy"] == "personne_a_charge"
    # print("personnes a charge per foyer:", data_people[data_people["quifoy"] == "personne_a_charge"].groupby("idfoy").size())
    # print("total personnes_a_charge:", (data_people["quifoy"] == "personne_a_charge").sum())
    # print("personnes_a_charge with statut_marital == 1 (should be very low):", len(data_people[(data_people["quifoy"] == "personne_a_charge") & (data_people["statut_marital"] == 1)]))
    # data_people.loc[est_a_charge, ["total_taxes_before_reform", "total_taxes_after_reform", "tax_difference"]] = 0

    # in our data we do not have capital revenue (rvcm in OpenFisca) 
    # so we just rank people according to their normal income 
    # (otherwise we would have removed capital earning since they are not a regular stream of income)
    data_people['total_earning'] = data_people[earnings_columns].sum(axis=1)
    data_people['total_earning_inflated'] = data_people['total_earning']*(1+inflation_coeff)
    data_people['earnings_rank'] = data_people['total_earning'].rank().astype(int)




    foyer_earnings = data_people.groupby("idfoy")["total_earning"].sum()
    foyer_earnings_inflated = data_people.groupby("idfoy")["total_earning_inflated"].sum()

    def foyer_rate(tax, earnings):
        # if tax is 0 returns 0 (even if earnings is 0)
        # if tax > 0 and earnings > 0 returns tax/earnings
        # if tax > 0 and earnings = 0 (should happen rarely, TBC) returns NaN
        tax = pandas.Series(tax, index=earnings.index)
        return (tax / earnings.where(earnings > 0)).where(tax != 0, 0.0)
    
    n_foyers = len(total_taxes_before_reform)
    earnings_before = foyer_earnings.reindex(numpy.arange(n_foyers))
    earnings_after = foyer_earnings_inflated.reindex(numpy.arange(n_foyers))

    # 1) idfoy must be positional 0..n-1 for the map/reindex to align
    assert data_people["idfoy"].isin(numpy.arange(n_foyers)).all()

    foyers = pandas.DataFrame({
        "idfoy": numpy.arange(n_foyers),
        "rate_before": foyer_rate(tax_foyer_before, earnings_before),
        "rate_after": foyer_rate(tax_foyer_after, earnings_after),
    })

    # 2) foyers with no adult member (all children) vanish from data_people after the age filter
    #    -> their foyer earnings become NaN after reindex
    # 3) foyers with zero total earnings -> inf rate
    print("Checking nan and inf", foyers[numpy.isnan(foyers["rate_before"]) | numpy.isinf(foyers["rate_before"])])
    
    data_people["average_tax_rate_before_reform"] = data_people["idfoy"].map(foyers.set_index("idfoy")["rate_before"])
    data_people["average_tax_rate_after_reform"] = data_people["idfoy"].map(foyers.set_index("idfoy")["rate_after"])


    # remark : here I build this average at the individual level, while it should rather be at the foyer fiscal level.
    # but for single does not change anything. for married couples since both tax and earnings are split equally the ratio is actually the same. so it's equivalent and has no impact
    # data_people['average_tax_rate_before_reform_old'] = data_people['total_taxes_before_reform']/data_people['total_earning']
    # data_people['average_tax_rate_after_reform_old'] = data_people['total_taxes_after_reform']/data_people['total_earning_inflated']

    # actually it's better to compute average tax rate at the foyer level to account for foyer that have the same tax by construction but that have different earnings (not married) for each foyer member (ex : idfoy=3 for -y 2019)
    # but issue in this code since you sum taxes needed for married couples that were split but for unmarried adds more complexity 
    # so we move these lines before the married tax split
    # foyer_tax_before = data_people.groupby("idfoy")["total_taxes_before_reform"].transform("sum")
    # foyer_earnings = data_people.groupby("idfoy")["total_earning"].transform("sum")
    # foyer_tax_after = data_people.groupby("idfoy")["total_taxes_after_reform"].transform("sum")
    # foyer_earnings_inflated = data_people.groupby("idfoy")["total_earning_inflated"].transform("sum")

    # data_people["average_tax_rate_before_reform"] = foyer_tax_before / foyer_earnings
    # data_people["average_tax_rate_after_reform"] = foyer_tax_after / foyer_earnings_inflated

    avg_before_by_foyer = (
        data_people.groupby("idfoy")["average_tax_rate_before_reform"]
        .mean()
        .reindex(numpy.arange(len(average_tax_rate_before_reform_simulation)))   # align positionally with the simulation output
    )
    avg_after_by_foyer = (
        data_people.groupby("idfoy")["average_tax_rate_after_reform"]
        .mean()
        .reindex(numpy.arange(len(average_tax_rate_after_reform_simulation)))
    )

    pandas.options.display.max_rows = 30  

    comparison_before = pandas.DataFrame({
        "idfoy": numpy.arange(len(average_tax_rate_before_reform_simulation)),
        "computed": avg_before_by_foyer.values,
        "simulation": average_tax_rate_before_reform_simulation,
        "rni" : rni_before,
        "rbg" : rbg_before,
        "y" : data_people.groupby("idfoy")["total_earning"].sum().reindex(numpy.arange(len(average_tax_rate_before_reform_simulation))),
        "irpp" : -total_taxes_before_reform,
        #"traitements_salaires_pensions_rentes" : simulation.calculate('traitements_salaires_pensions_rentes', beginning_reform),
        #"salaires_computed" : data_people[['salaire_de_base','primes_fonction_publique','traitement_indiciaire_brut']].sum().reindex(numpy.arange(len(average_tax_rate_before_reform_simulation))).values
    })

    comparison_after = pandas.DataFrame({
        "idfoy": numpy.arange(len(average_tax_rate_after_reform_simulation)),
        "computed": avg_after_by_foyer.values,
        "simulation": average_tax_rate_after_reform_simulation,
        "rni" : rni_after,
        "rbg" : rbg_after,
        "y" : data_people.groupby("idfoy")["total_earning_inflated"].sum().reindex(numpy.arange(len(average_tax_rate_after_reform_simulation))),            
    })

    print("avg tax rates before reform (computed vs simulation, per foyer fiscal)")
    print(comparison_before)
    print("avg tax rates after reform (computed vs simulation, per foyer fiscal)")
    print(comparison_after)

    print("Data people print")
    cols = ["idfoy", "average_tax_rate_before_reform", "total_taxes_before_reform", "total_earning", "statut_marital", "quifoy", "age", "marginal_tax_rate_before_reform"]
    #mask = (data_people["idfoy"] <= 15) & (data_people["total_taxes_before_reform"] > 0)
    mask = (data_people["idfoy"] == 10) 
    print(data_people.loc[mask, cols])
    # what we see here is that a foyer with 2 people that are not married have the same tax by construction but not same earnings and computed average tax rate
    # in conclusion here is the formula. 
    # for married couples (marital_status=1), average tax rate = total_taxes 1 person/total_earnings 1 person = (equal split)  sum total_taxes 2 people (full total tax of the foyer) / sum total_earnings 2 people (full total earning of the foyer)
    # for foyers that fill together but are single (marital_status=2), average tax rate = total_taxes 1 person (full total tax of the foyer in the dataframe data_people) /sum total_earnings all people (full total earning of the foyer)
    # for singles only one line in the foyer so we perform the ratio
    # what about foyers with more than 2 people ? rate is correct since you take the tax from the simulation at the foyer level and you divide by the sum of all earnings. 
    # however pay attention to total_taxes_before_reform column itself (adult children of married foyers show T/2). I corrected this above with the line est_a_charge
    
    
    
    # TODO handle case idfoy=10 in 2019 not same marital status across people. 
    # but my computations are still correct in this case (model only looks at the declarant principal)

    # married_per_foyer = data_people[data_people["statut_marital"] == 1].groupby("idfoy").size()
    # print("foyers with exactly one married member (should be 0):", (married_per_foyer == 1).sum())
    # print(data_people.loc[data_people["idfoy"].isin(married_per_foyer[married_per_foyer == 1].index),
    #                     ["idfoy", "quifoy", "statut_marital", "age"]])

    # finally i made the change before entering the simulation because being married has an influence on how the tax is computed by Openfisca

    married_per_foyer = data_people[data_people["statut_marital"] == 1].groupby("idfoy").size()
    weird_foyers = married_per_foyer[married_per_foyer == 1].index   # foyers with exactly one married member

    married_alone = data_people[data_people["idfoy"].isin(weird_foyers) & (data_people["statut_marital"] == 1)]
    partner_not_married = data_people[data_people["idfoy"].isin(weird_foyers) & (data_people["statut_marital"] != 1)]

    cols = ["idfoy", "quifoy", "statut_marital", "age"]
    print("married but alone in their foyer:", len(married_alone))
    print(married_alone[cols])
    print("not married but in a foyer with a married person:", len(partner_not_married))
    print(partner_not_married[cols])

    # print("avg tax rates before reform", avg_by_household)
    # print("avg tax rates before reform (simulation computed for comparison)", average_tax_rate_before_reform_simulation)
    # print("avg tax rates after reform", data_people['average_tax_rate_after_reform'])
    # print("avg tax rates after reform (simulation computed for comparison)", average_tax_rate_after_reform_simulation)

    list_ETI = [0., 0.25, 1., 1.25]
    # formulas of the paper appendix C 
    # y1 = [1 - (tau_1 - tau_0)/(1 - tau_0) ETI]y0
    # R = t1 y1 - t0 y0
    for ETI in list_ETI:
        data_people[f"total_earning_after_reform_{ETI}"] = (1 - (data_people["marginal_tax_rate_after_reform"]-data_people["marginal_tax_rate_before_reform"])/(1 - data_people["marginal_tax_rate_before_reform"])*ETI)*data_people["total_earning"]
        data_people[f'individual_revenue_effect_{ETI}'] = data_people["average_tax_rate_after_reform"]*data_people[f"total_earning_after_reform_{ETI}"] - data_people['average_tax_rate_before_reform']*data_people["total_earning"]

    # very few individuals have weight 0 for years 2002 and 2003, we remove them (a bit weird)
    print("number outliers removed : null weights", len(data_people[data_people["wprm"] == 0]))
    data_people = data_people[data_people["wprm"] != 0]

    print("number outliers removed : negative earnings", len(data_people[data_people["total_earning"] < 0]))
    data_people = data_people[data_people["total_earning"] >= 0] # we remove negative earnings 


    # we sort the dataframe by earnings so that the cumulative sum of the weights gives info about deciles
    work_df = data_people.sort_values(by='earnings_rank')
    work_df['cum_weight'] = work_df['wprm'].cumsum()

    # we compute the total_weight that helps us define the deciles and centiles
    total_weight = work_df['wprm'].sum()
    tab_names_quantiles = ["decile", "centile", "vingtile"]
    tab_values_quantiles = [10, 100, 20]
    for j in range(len(tab_names_quantiles)):
        quantiles = [total_weight/tab_values_quantiles[j]*i for i in range(1,tab_values_quantiles[j]+1)]
        work_df[tab_names_quantiles[j]] = numpy.searchsorted(quantiles, work_df['cum_weight']) + 1
        work_df.loc[work_df['cum_weight'] > quantiles[-1], tab_names_quantiles[j]] = tab_values_quantiles[j]

    work_df["mtr_ratio_before"] = work_df["marginal_tax_rate_before_reform"]/(1 - work_df["marginal_tax_rate_before_reform"])
    work_df["mtr_ratio_after"] = work_df["marginal_tax_rate_after_reform"]/(1 - work_df["marginal_tax_rate_after_reform"])
    

    print("data_people", work_df)

    work_df.to_csv(f'excel/{beginning_reform}-{end_reform}/people_adults_{beginning_reform}-{end_reform}.csv', index=False)




simulate_without_reform()