import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from scipy import stats

import seaborn as sb

import arcpy
import os
from arcgis.features import GeoAccessor, GeoSeriesAccessor

#Turning feature layer directly into a spatial dataframe 
surveyEW = pd.DataFrame.spatial.from_featureclass("Survey_point")

#Adding columns that aggregate responses for statistical analysis

surveyEW['agg_long_texts'] = surveyEW[['current_residency_other','place_before_mel_other','evacuate_area_before_mel','place_when_mel_other','damage_type_other','lost_items_other','sig_awareness_other','sig_awareness_why','habitable_after_mel_other','habitable_recover_time_other','lost_access_type_other','power_recover_dur_other','road_recover_dur_other','water_recover_dur_other','gas_recover_dur_other', 'cope_access','support_access_other', 'support_descr','notes']].fillna("").astype(str).agg(' '.join, axis=1)


cond1 = surveyEW['power_recover_dur'].str.fullmatch('Only partially returned', case=False, na=False)
cond2 = surveyEW['power_recover_dur'].str.fullmatch('Not returned', case=False, na=False)
cond3 = surveyEW['power_recover_dur'].str.fullmatch('More than 6 months', case=False, na=False)
cond4 = surveyEW['power_recover_dur'].str.fullmatch('Between 3 to six months', case=False, na=False)
surveyEW['long_power_loss'] = np.where(cond1|cond2|cond3, "Yes", "No")
surveyEW['sustained_power_loss'] = np.where(cond1|cond2|cond3|cond4, "Yes", "No")

cond5 = surveyEW['water_recover_dur'].str.fullmatch('Only partially returned', case=False, na=False)
cond6 = surveyEW['water_recover_dur'].str.fullmatch('Not returned', case=False, na=False)
cond7 = surveyEW['water_recover_dur'].str.fullmatch('More than 6 months', case=False, na=False)
cond8 = surveyEW['water_recover_dur'].str.fullmatch('Between 3 to six months', case=False, na=False)
surveyEW['long_water_loss'] = np.where(cond5|cond6|cond7, "Yes", "No")
surveyEW['sustained_water_loss'] = np.where(cond5|cond6|cond7|cond8, "Yes", "No")

surveyEW['no_support'] = np.where(surveyEW['support_acess'].str.fullmatch('None', case=False, na=False), "None", "Some")

cond9 = surveyEW['support_acess'].str.fullmatch('None', case=False, na=False)
cond10 = surveyEW['support_acess'].str.fullmatch('Support_from_friends_family_nei', case=False, na=False)
cond11 = surveyEW['support_acess'].str.fullmatch('Aid_from_Jamaican_charity', case=False, na=False)
surveyEW['support_low'] = np.where(cond9|cond10|cond11, "Yes", "No")

surveyEW['solar'] = np.where(surveyEW['agg_long_texts'].str.contains('Solar', case=False, na=False), "solar", "none")

surveyEW['agg_long_texts'] = surveyEW['agg_long_texts'].str.replace("Gernerator", "generator", case=False)
cond12 = surveyEW['agg_long_texts'].str.contains('generator', case=False, na=False)
cond13 = surveyEW['agg_long_texts'].str.contains('delco', case=False, na=False)
surveyEW['generator_access'] = np.where(cond12|cond13, "generator", "none")
surveyEW['num_resid_household'] = surveyEW['num_resid_household'].replace(23, 2)
surveyEW['num_resid_household'] = surveyEW['num_resid_household'].replace(417, 4)
surveyEW['num_resid_household'] = surveyEW['num_resid_household'].replace(0, 1)


surveyEW[surveyEW.duplicated(subset=['x', 'y'], keep=False)]

survey_nodrop=surveyEW.copy()
surveyEW = surveyEW.drop_duplicates(subset=['x', 'y'], keep="first")

# SECTION 1: GEOGRAPHY (ELEVATION, DIST TO MELISSA)

# SECTION 1a: Bivariate statistics: 
#Elevation vs power loss, water loss, and access to solar, generator, support

#testing for normality in each group 
stats.shapiro(surveyEW.groupby('long_power_loss').get_group('Yes').z.dropna())

stats.shapiro(surveyEW.groupby('long_power_loss').get_group('No').z.dropna())

#Mann Whitney for non-normal
stats.mannwhitneyu(surveyEW.groupby('long_power_loss').get_group('Yes').z.dropna(), surveyEW.groupby('long_power_loss').get_group('No').z.dropna(), alternative='two-sided')

surveyEW.long_power_loss.dropna().value_counts()

stats.shapiro(surveyEW.groupby('sustained_power_loss').get_group('Yes').z.dropna())

stats.shapiro(surveyEW.groupby('sustained_power_loss').get_group('No').z.dropna())

stats.mannwhitneyu(surveyEW.groupby('sustained_power_loss').get_group('Yes').z.dropna(), surveyEW.groupby('sustained_power_loss').get_group('No').z.dropna(), alternative='two-sided')

surveyEW.sustained_power_loss.dropna().count()

surveyEW.sustained_power_loss.dropna().value_counts()

stats.shapiro(surveyEW.groupby('long_water_loss').get_group('Yes').z.dropna())

stats.shapiro(surveyEW.groupby('long_water_loss').get_group('No').z.dropna())

stats.mannwhitneyu(surveyEW.groupby('long_water_loss').get_group('Yes').z.dropna(), surveyEW.groupby('long_water_loss').get_group('No').z.dropna(), alternative='two-sided')

surveyEW.long_water_loss.dropna().count()

surveyEW.long_water_loss.dropna().value_counts()

stats.shapiro(surveyEW.groupby('sustained_water_loss').get_group('Yes').z.dropna())

stats.shapiro(surveyEW.groupby('sustained_water_loss').get_group('No').z.dropna())

stats.mannwhitneyu(surveyEW.groupby('sustained_water_loss').get_group('Yes').z.dropna(), surveyEW.groupby('sustained_water_loss').get_group('No').z.dropna(), alternative='two-sided')

surveyEW.sustained_water_loss.dropna().count()

surveyEW.sustained_water_loss.dropna().value_counts()

stats.shapiro(surveyEW.groupby('no_support').get_group('None').z.dropna())

stats.shapiro(surveyEW.groupby('no_support').get_group('Some').z.dropna())

stats.mannwhitneyu(surveyEW.groupby('no_support').get_group('None').z.dropna(), surveyEW.groupby('no_support').get_group('Some').z.dropna(), alternative='two-sided')

surveyEW.no_support.dropna().count()

surveyEW.no_support.dropna().value_counts()

stats.shapiro(surveyEW.groupby('support_low').get_group('Yes').z.dropna())

stats.shapiro(surveyEW.groupby('support_low').get_group('No').z.dropna())

stats.mannwhitneyu(surveyEW.groupby('support_low').get_group('Yes').z.dropna(), surveyEW.groupby('support_low').get_group('No').z.dropna(), alternative='two-sided')

surveyEW.support_low.dropna().count()

surveyEW.support_low.dropna().value_counts()

stats.shapiro(surveyEW.groupby('solar').get_group('solar').z.dropna())

stats.shapiro(surveyEW.groupby('solar').get_group('none').z.dropna())

stats.mannwhitneyu(surveyEW.groupby('solar').get_group('solar').z.dropna(), surveyEW.groupby('solar').get_group('none').z.dropna(), alternative='two-sided')

surveyEW.solar.dropna().count()

surveyEW.solar.dropna().value_counts()

stats.shapiro(surveyEW.groupby('generator_access').get_group('generator').z.dropna())

stats.shapiro(surveyEW.groupby('generator_access').get_group('none').z.dropna())

stats.mannwhitneyu(surveyEW.groupby('generator_access').get_group('generator').z.dropna(), surveyEW.groupby('generator_access').get_group('none').z.dropna(), alternative='two-sided')

surveyEW.generator_access.dropna().count()

surveyEW.generator_access.dropna().value_counts()

# Section 1b: Near Distance analysis

import arcpy
import pandas as pd
from arcgis.features import GeoAccessor, GeoSeriesAccessor

arcpy.env.overwriteOutput = True

survey_fc = r"C:\Users\at_ho\OneDrive\Documents\ArcGIS\Projects\Atlantic hurricanes\Atlantic hurricanes.gdb\Survey_EW"
#hurricanes dataframe is in a separate notebook; it uses data from IBTrACS url to download hurricane tracks

existing_fields = [f.name for f in arcpy.ListFields(survey_fc)]
fields_to_remove = ["dist_from_h_mel_eye", "fid_h_mel_eye", "dist_from_hur_mel_eye", "fid_hur_mel_eye","dist_from_hurr_mel_eye", "fid_hurr_mel_eye", "NEAR_DIST", "NEAR_FID"]

for field in fields_to_remove:
    if field in existing_fields:
        arcpy.management.DeleteField(survey_fc, field)

melissa_points = hurricanes[(hurricanes['NAME'] == 'MELISSA') & (hurricanes['SEASON'] == 2025)]
melissa_spatial = pd.DataFrame.spatial.from_xy(melissa_points, "LON", "LAT") # Use 'x' and 'y' if LON/LAT throws an error
melissa_fc = "memory/Melissa_Track"
melissa_spatial.spatial.to_featureclass(melissa_fc)

arcpy.analysis.Near(survey_fc, melissa_fc, method="GEODESIC")

arcpy.management.AlterField(survey_fc, "NEAR_DIST", "dist_from_h_mel_eye", "dist_from_h_mel_eye")
arcpy.management.AlterField(survey_fc, "NEAR_FID", "fid_h_mel_eye", "fid_h_mel_eye")

surveyEWM = pd.DataFrame.spatial.from_featureclass(survey_fc)

surveyEWM.dist_from_h_mel_eye.count()

surveyEWM.duplicated(subset=['x', 'y']).any()

surveyEWM[surveyEWM.duplicated(subset=['x', 'y'], keep=False)].sort_values(by=['x','y'])

surveyEWM.drop_duplicates(subset=['x', 'y'], keep='first')

surveyEW = pd.merge(
    surveyEW, 
    surveyEWM[['x', 'y', 'z','dist_from_h_mel_eye']], 
    on=['x', 'y','z'], 
    how='left'
)

surveyEW['dist_melissa_km'] = surveyEW['dist_from_h_mel_eye'] / 1000

surveyEW.dist_melissa_km.count()

#creating categories and likelihood binaries for logistic regressions
surveyEW['Elevation_100m'] = surveyEW['z'] / 100 #to measure impact per every 100m rise
surveyEW['generator_binary'] = surveyEW['generator_access'].map({'generator': 1, 'none': 0})
surveyEW['solar_binary'] = surveyEW['solar'].map({'solar': 1, 'none': 0})
surveyEW['no_support_binary'] = surveyEW['no_support'].map({'Some': 1, 'None': 0})
surveyEW['support_low_binary'] = surveyEW['support_low'].map({'Yes': 1, 'No': 0})
surveyEW['long_power_loss_binary'] = surveyEW['long_power_loss'].map({'Yes': 1, 'No': 0})
surveyEW['sustained_power_loss_binary'] = surveyEW['sustained_power_loss'].map({'Yes': 1, 'No': 0})
surveyEW['long_water_loss_binary'] = surveyEW['long_water_loss'].map({'Yes': 1, 'No': 0})
surveyEW['sustained_water_loss_binary'] = surveyEW['sustained_water_loss'].map({'Yes': 1, 'No': 0})


surveyEW['dist_from_h_mel_eye'] = pd.to_numeric(surveyEW['dist_from_h_mel_eye'], errors='coerce')
surveyEW['dist_melissa_km'] = pd.to_numeric(surveyEW['dist_melissa_km'], errors='coerce')

surveyEW.groupby('generator_access')[['dist_melissa_km', 'z']].mean()

surveyEW.groupby('generator_access')[['dist_melissa_km', 'z']].std()

formula_power = "long_power_loss_binary ~ Elevation_100m + dist_melissa_km"
model_power = smf.logit(formula_power, data=surveyEW.dropna(subset=['long_power_loss','Elevation_100m'])).fit()
model_power.summary()

odds_power=np.exp( model_power.params)
percentages_power=(odds_power -1)* 100
percentages_power

odds_power

odds_CI_power = np.exp(model_power.conf_int())
odds_CI_power 

formula_sus_power = "sustained_power_loss_binary ~ Elevation_100m + dist_melissa_km"
model_sus_power = smf.logit(formula_sus_power, data=surveyEW.dropna(subset=['sustained_power_loss','Elevation_100m'])).fit()
model_sus_power.summary()

np.exp(model_sus_power.params)

((np.exp(model_sus_power.params)) -1)* 100

np.exp(model_sus_power.conf_int())

formula_water = "long_water_loss_binary ~ Elevation_100m + dist_melissa_km"
model_water = smf.logit(formula_water, data=surveyEW.dropna(subset=['long_water_loss','Elevation_100m'])).fit()
model_water.summary()

np.exp(model_water.params)

((np.exp(model_water.params)) -1)* 100

np.exp(model_water.conf_int())

formula_sus_water = "sustained_water_loss_binary ~ Elevation_100m + dist_melissa_km"
model_sus_water = smf.logit(formula_sus_water, data=surveyEW.dropna(subset=['sustained_water_loss','Elevation_100m'])).fit()
model_sus_water.summary()

np.exp(model_sus_water.params)

((np.exp(model_sus_water.params)) -1)* 100

np.exp(model_sus_water.conf_int())

formula_no_support = "no_support_binary ~ Elevation_100m + dist_melissa_km"
model_no_support = smf.logit(formula_no_support, data=surveyEW.dropna(subset=['no_support_binary','Elevation_100m'])).fit()
model_no_support.summary()

np.exp(model_no_support.params)

((np.exp(model_no_support.params)) -1)* 100

np.exp(model_no_support.conf_int())

formula_support_low = "support_low_binary ~ Elevation_100m + dist_melissa_km"
model_support_low = smf.logit(formula_support_low, data=surveyEW.dropna(subset=['support_low_binary','Elevation_100m'])).fit()
model_support_low.summary()

np.exp(model_support_low.params)

((np.exp(model_support_low.params)) -1)* 100

np.exp(model_support_low.conf_int())

formula_solar_z = "solar_binary ~ Elevation_100m + dist_melissa_km"
model_solar_z = smf.logit(formula_solar_z, data=surveyEW.dropna(subset=['solar_binary','Elevation_100m'])).fit()
model_solar_z.summary()

np.exp(model_solar_z.params)

((np.exp(model_solar_z.params)) -1)* 100

np.exp(model_solar_z.conf_int())

formula_generator_z = "generator_binary ~ Elevation_100m + dist_melissa_km"
model_generator_z = smf.logit(formula_generator_z, data=surveyEW.dropna(subset=['generator_binary','Elevation_100m'])).fit()
model_generator_z.summary()

coeffs_generator_z = model_generator_z.params
odds_generator_z=np.exp(coeffs_generator_z)
percentages_generator_z=(odds_generator_z -1)* 100
percentages_generator_z

np.exp(model_generator_z.params)

((np.exp(model_generator_z.params)) -1)* 100

np.exp(model_generator_z.conf_int())

# generate ranges to apply predictions to
elev_range = np.linspace(surveyEW.Elevation_100m.min(), surveyEW.Elevation_100m.max(), 100)
dist_mel_range = np.linspace(surveyEW.dist_melissa_km.min(), surveyEW.dist_melissa_km.max(), 100)

df_elev = pd.DataFrame({'Elevation_100m': elev_range})
df_elev['dist_melissa_km'] = surveyEW['dist_melissa_km'].mean() #hold constant

df_dist = pd.DataFrame({'dist_melissa_km': dist_mel_range})
df_dist['Elevation_100m'] = surveyEW['Elevation_100m'].mean() #hold constant

#predict probabilities
prob_power_elev = model_sus_power.predict(df_elev)
prob_water_elev = model_sus_water.predict(df_elev)
prob_power_dist = model_sus_power.predict(df_dist)
prob_water_dist = model_sus_water.predict(df_dist)

# Assemble for plotting - multiply to return to metres
plot_elev_power = pd.DataFrame({
    'Elevation (m)': elev_range * 100, 
    'Probability': prob_power_elev,
    'Service': 'Power Loss'
})

plot_elev_water = pd.DataFrame({
    'Elevation (m)': elev_range * 100,
    'Probability': prob_water_elev,
    'Service': 'Water Loss'
})

plot_dist_power = pd.DataFrame({
    'Distance from Melissa (km)': dist_mel_range, 
    'Probability': prob_power_dist,
    'Service': 'Power Loss'
})

plot_dist_water = pd.DataFrame({
    'Distance from Melissa (km)': dist_mel_range,
    'Probability': prob_water_dist,
    'Service': 'Water Loss'
})

# stack curves
elev_curve = pd.concat([plot_elev_power, plot_elev_water], ignore_index=True)
dist_curve = pd.concat([plot_dist_power, plot_dist_water], ignore_index=True)

#curves plot in a notebook for figures

#SECTION 2: DEMOGRAPHIC FACTORS (age, gender, household size)

#SECTION 2a: 
#crosstabs for age, gender, and household size for small n detections
pd.crosstab(surveyEW.age_group, surveyEW.solar)

surveyEW.generator_access.count()

pd.crosstab(surveyEW.age_group, surveyEW.generator_access)

pd.crosstab(surveyEW.age_group, surveyEW.support_low)

pd.crosstab(surveyEW.age_group, surveyEW.no_support)

surveyEW.groupby('gender_presentation')[['no_support','support_low', 'solar', 'generator_access']].count()

pd.crosstab(surveyEW['gender_presentation'], surveyEW['generator_access'])

pd.crosstab(surveyEW['no_support'], surveyEW['gender_presentation'], normalize='columns') * 100

surveyEW.groupby('generator_access').get_group('generator').num_resid_household.mean()

surveyEW.age_group.value_counts()

# merging age and number of household categories because n is too small in some cases
age_dict={
    "18-25": "18-35",
    "26-35": "18-35",
    "36-45": "36-45",
    "46-55": "46-55",
    "56-65": "56-65",
    "66-75": "66-75",
    "over 75": "over 75"
}
surveyEW['age_merge']=surveyEW['age_group'].map(age_dict)
household_dict={
    1: "1",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "over 6",
    8: "over 6",
    9: "over 6",
    10: "over 6",
    11: "over 6",
}
surveyEW['household_merge']= surveyEW['num_resid_household'].map(household_dict)

#removing age and gender Other (n too small) separately for chi squared
surveyEW_g = surveyEW[surveyEW['gender_presentation']!= str('other')].copy()
surveyEW_age = surveyEW[surveyEW['age_group']!= str('other')].copy()

#drop all "other" categories and collapsing merges for regressions
survey_coll = surveyEW[
    (surveyEW['gender_presentation'] != 'other') & 
    (surveyEW['age_group'] != 'other')
].copy()
survey_coll['gender_presentation'] = survey_coll['gender_presentation'].astype('category')
survey_coll['age_merge'] = survey_coll['age_merge'].astype('category')
survey_coll['household_merge'] = survey_coll['household_merge'].astype('category')


#SECTION 2b: bivariate statistics

stats.shapiro(surveyEW_g.groupby('gender_presentation').get_group('Male').z.dropna())

stats.shapiro(surveyEW_g.groupby('gender_presentation').get_group('Female').z.dropna())

stats.mannwhitneyu(surveyEW_g.groupby('gender_presentation').get_group('Male').z.dropna(), surveyEW_g.groupby('gender_presentation').get_group('Female').z.dropna(), alternative='two-sided')

surveyEW_g.groupby('gender_presentation').get_group('Female').z.mean()

surveyEW_g.groupby('gender_presentation').get_group('Male').z.mean()

surveyEW_g.gender_presentation.value_counts()

stats.mannwhitneyu(surveyEW_g.groupby('gender_presentation').get_group('Male').num_resid_household.dropna(), surveyEW_g.groupby('gender_presentation').get_group('Female').num_resid_household.dropna(), alternative='two-sided')

#using disaggregated household size for mean
surveyEW_g.groupby('gender_presentation').get_group('Female').num_resid_household.dropna().mean()

surveyEW_g.groupby('gender_presentation').get_group('Male').num_resid_household.dropna().mean()

pd.crosstab(surveyEW_g.gender_presentation,surveyEW_g.no_support)

stats.chi2_contingency(pd.crosstab(surveyEW_g.gender_presentation, surveyEW_g.no_support))

pd.crosstab(surveyEW_g.gender_presentation,surveyEW_g.support_low)

stats.chi2_contingency(pd.crosstab(surveyEW_g.gender_presentation, surveyEW_g.support_low))

pd.crosstab(surveyEW_g.gender_presentation,surveyEW_g.solar)

stats.chi2_contingency(pd.crosstab(surveyEW_g.gender_presentation, surveyEW_g.solar))

pd.crosstab(surveyEW_g.gender_presentation,surveyEW_g.generator_access)

stats.chi2_contingency(pd.crosstab(surveyEW_g.gender_presentation, surveyEW_g.generator_access))

#doing test for normality on largest age group only
stats.shapiro(surveyEW_age.groupby('age_group').get_group('56-65').z.dropna())

groups=[group.dropna() for name, group in surveyEW_age.groupby('age_group')['z']]
stats.kruskal(*groups)

surveyEW_age.age_group.count()

surveyEW_age.groupby('age_group').z.mean()

surveyEW_age.groupby('age_group').z.std()

groups=[group.dropna() for name, group in surveyEW_age.groupby('age_group')['num_resid_household']]
stats.kruskal(*groups)

surveyEW_age.groupby('age_group')['num_resid_household'].mean()

stats.chi2_contingency(pd.crosstab(surveyEW_age.age_merge, surveyEW_age.solar))

stats.chi2_contingency(pd.crosstab(surveyEW_age.age_merge, surveyEW_age.generator_access))

stats.chi2_contingency(pd.crosstab(surveyEW_age.age_merge, surveyEW_age.no_support))

stats.chi2_contingency(pd.crosstab(surveyEW_age.age_merge, surveyEW_age.support_low))

#n for household size (not asked in all surveys)
surveyEW.num_resid_household.dropna().count()

stats.spearmanr(surveyEW['num_resid_household'], surveyEW['z'], nan_policy='omit')

stats.mannwhitneyu(surveyEW.groupby('solar').get_group('solar').num_resid_household.dropna(), surveyEW.groupby('solar').get_group('none').num_resid_household.dropna(), alternative='two-sided')

surveyEW.groupby('solar').get_group('none').num_resid_household.dropna().mean()

stats.mannwhitneyu(surveyEW.groupby('generator_access').get_group('generator').num_resid_household.dropna(), surveyEW.groupby('generator_access').get_group('none').num_resid_household.dropna(), alternative='two-sided')

stats.mannwhitneyu(surveyEW.groupby('no_support').get_group('None').num_resid_household.dropna(), surveyEW.groupby('no_support').get_group('Some').num_resid_household.dropna(), alternative='two-sided')

stats.mannwhitneyu(surveyEW.groupby('support_low').get_group('Yes').num_resid_household.dropna(), surveyEW.groupby('support_low').get_group('No').num_resid_household.dropna(), alternative='two-sided')

#SECTION 2c) Logit regressions on demographic factors

#Regressions 
formula_dem_no_support = "no_support_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + Elevation_100m"
model_dem_no_support = smf.logit(formula_dem_no_support, data=survey_coll.dropna(subset=['no_support_binary','gender_presentation','age_merge','Elevation_100m'])).fit()
model_dem_no_support.summary()

np.exp(model_dem_no_support.params)

((np.exp(model_dem_no_support.params))-1)*100

np.exp(model_dem_no_support.conf_int())

formula_dem_support_low = "support_low_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + Elevation_100m"
model_dem_support_low = smf.logit(formula_dem_support_low, data=survey_coll.dropna(subset=['support_low_binary','gender_presentation','age_merge','Elevation_100m'])).fit()
model_dem_support_low.summary()

np.exp(model_dem_support_low.params)

((np.exp(model_dem_support_low.params))-1)*100

np.exp(model_dem_support_low.conf_int())

formula_dem_solar = "solar_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + Elevation_100m"
model_dem_solar = smf.logit(formula_dem_solar, data=survey_coll.dropna(subset=['solar_binary','gender_presentation','age_merge','Elevation_100m'])).fit()
model_dem_solar.summary()

np.exp(model_dem_solar.params)

((np.exp(model_dem_solar.params))-1)*100

np.exp(model_dem_solar.conf_int())

formula_dem_generator = "generator_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + Elevation_100m"
model_dem_generator = smf.logit(formula_dem_generator, data=survey_coll.dropna(subset=['generator_binary','gender_presentation','age_merge','Elevation_100m'])).fit()
model_dem_generator.summary()

np.exp(model_dem_generator.params)

((np.exp(model_dem_generator.params))-1)*100

np.exp(model_dem_generator.conf_int())

#Regressions 
formula_dem_no_supportH = "no_support_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + num_resid_household + Elevation_100m"
model_dem_no_supportH = smf.logit(formula_dem_no_supportH, data=survey_coll.dropna(subset=['no_support_binary','gender_presentation','age_merge', 'num_resid_household','Elevation_100m'])).fit()
model_dem_no_supportH.summary()

np.exp(model_dem_no_supportH.params)

((np.exp(model_dem_no_supportH.params))-1)*100

np.exp(model_dem_no_supportH.conf_int())

#Regressions 
formula_dem_support_lowH = "support_low_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + num_resid_household + Elevation_100m"
model_dem_support_lowH = smf.logit(formula_dem_support_lowH, data=survey_coll.dropna(subset=['support_low_binary','gender_presentation','age_merge', 'num_resid_household','Elevation_100m'])).fit()
model_dem_support_lowH.summary()

np.exp(model_dem_support_lowH.params)

((np.exp(model_dem_support_lowH.params))-1)*100

np.exp(model_dem_support_lowH.conf_int())

#Regressions 
formula_dem_solarH = "solar_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + num_resid_household + Elevation_100m"
model_dem_solarH = smf.logit(formula_dem_solarH, data=survey_coll.dropna(subset=['solar_binary','gender_presentation','age_merge', 'num_resid_household','Elevation_100m'])).fit()
model_dem_solarH.summary()

np.exp(model_dem_solarH.params)

((np.exp(model_dem_solarH.params))-1)*100

np.exp(model_dem_solarH.conf_int())

#Regressions 
formula_dem_generatorH = "generator_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + num_resid_household + Elevation_100m"
model_dem_generatorH = smf.logit(formula_dem_generatorH, data=survey_coll.dropna(subset=['generator_binary','gender_presentation','age_merge', 'num_resid_household','Elevation_100m'])).fit()
model_dem_generatorH.summary()

np.exp(model_dem_generatorH.params)

((np.exp(model_dem_generatorH.params))-1)*100

np.exp(model_dem_generatorH.conf_int())

factor = ["sus_power","sus_water", "no_support", "support_low", "solar", "generator", "sus_powerH","sus_waterH", "no_supportH", "support_lowH", "solarH", "generatorH"] 
model_type = ["base", "household"]
var_factor =[]
log_odds = []
conf_int = []
pval = []
for x in factor:
    var_factor =  var_factor.append(str.concat("model_dem_" + x).params.index);
    log_odds =  log_odds.append(str.concat("model_dem_" + x).params.values);
    conf_int = conf_int.append(str.concat("model_dem_" + x).conf_int(alpha = 0.05));
    pval = pval.append(str.concat("model_dem_" + x).pvalues.values
    model = ["household" if str(x)[-1] =="H" else "base"
    


forest = pd.DataFrame({
    "Variable": var_factor,
    "Log_Odds": log_odds,
    "LowerCI_log": conf_int[0].values,
    "UpperCI_log": conf_int[0].values,
    "OddsRatio": np.exp(log_odds),
    "LowerCI": np.exp(conf_int[0].values),
    "UpperCI": np.exp(conf_int[0].values),
    "P-value": 
    "Model": model
})
df_elev['dist_melissa_km'] = surveyEW['dist_melissa_km'].mean() #hold constant

df_dist = pd.DataFrame({'dist_melissa_km': dist_mel_range})
df_dist['Elevation_100m'] = surveyEW['Elevation_100m'].mean() #hold constant

#predict probabilities
prob_power_elev = model_sus_power.predict(df_elev)
prob_water_elev = model_sus_water.predict(df_elev)
prob_power_dist = model_sus_power.predict(df_dist)
prob_water_dist = model_sus_water.predict(df_dist)

# Assemble for plotting - multiply to return to metres
plot_elev_power = pd.DataFrame({
    'Elevation (m)': elev_range * 100, 
    'Probability': prob_power_elev,
    'Service': 'Power Loss'
})

#Robustness check regression

survey_dropna_oth = survey_coll.dropna(subset=['num_resid_household']).copy()

survey_dropna_oth.age_group.count()

#Regressions 
formula_dem_no_support_230 = "no_support_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + Elevation_100m"
model_dem_no_support_230 = smf.logit(formula_dem_no_support_230, data=survey_dropna_oth.dropna(subset=['no_support_binary','gender_presentation','age_merge','Elevation_100m'])).fit()
model_dem_no_support_230.summary()

np.exp(model_dem_no_support_230.params)

((np.exp(model_dem_no_support_230.params))-1)*100

np.exp(model_dem_no_support_230.conf_int())

#Regressions 
formula_dem_support_low_230 = "support_low_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + Elevation_100m"
model_dem_support_low_230 = smf.logit(formula_dem_support_low_230, data=survey_dropna_oth.dropna(subset=['support_low_binary','gender_presentation','age_merge','Elevation_100m'])).fit()
model_dem_support_low_230.summary()

np.exp(model_dem_support_low_230.params)

((np.exp(model_dem_support_low_230.params))-1)*100

np.exp(model_dem_support_low_230.conf_int())

#Regressions 
formula_dem_solar_230 = "solar_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + Elevation_100m"
model_dem_solar_230 = smf.logit(formula_dem_solar_230, data=survey_dropna_oth.dropna(subset=['solar_binary','gender_presentation','age_merge','Elevation_100m'])).fit()
model_dem_solar_230.summary()

np.exp(model_dem_solar_230.params)

((np.exp(model_dem_solar_230.params))-1)*100

np.exp(model_dem_solar_230.conf_int())

#Regressions 
formula_dem_generator_230 = "generator_binary ~ C(gender_presentation, Treatment('Male')) + C(age_merge, Treatment('18-35')) + Elevation_100m"
model_dem_generator_230 = smf.logit(formula_dem_generator_230, data=survey_dropna_oth.dropna(subset=['generator_binary','gender_presentation','age_merge','Elevation_100m'])).fit()
model_dem_generator_230.summary()

#re-running solar logit regression with interaction term
#Regressions 
formula_dem_solarH_int = "solar_binary ~ C(gender_presentation, Treatment('Male')) * num_resid_household + C(age_merge, Treatment('18-35')) + Elevation_100m"
model_dem_solarH_int = smf.logit(formula_dem_solarH_int, data=survey_coll.dropna(subset=['solar_binary','gender_presentation','age_merge', 'num_resid_household','Elevation_100m'])).fit()
model_dem_solarH_int.summary()




