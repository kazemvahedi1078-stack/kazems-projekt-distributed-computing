#!/usr/bin/env python
# coding: utf-8

# # Group 12 – Lab 2 – IoT data: Smart Indoor Climate System
# 
# **Mål:** analysera sensordata, förutsäga innetemperaturen (T1) och använda prognosen för att styra ett enkelt värmesystem.
# 
# Lägg filen `KAG_energydata_complete.csv` i samma mapp som den här notebooken och kör cellerna uppifrån och ner (Shift + Enter).

# Importera biblioteken vi behöver
import pandas as pd                      # för att läsa och bearbeta tabelldata
import numpy as np                       # för matematik (t.ex. roten ur)
import matplotlib.pyplot as plt          # för att rita grafer

# Maskininlärningsmodeller och mått på fel från scikit-learn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ## Task 1 – Förstå och förbereda datan
# 
# ### 1.1 Läs in datan och sätt `date` som index

# Läs in CSV-filen till en tabell (DataFrame)
df = pd.read_csv("KAG_energydata_complete.csv")

# Gör om kolumnen 'date' från text till datum/tid
df["date"] = pd.to_datetime(df["date"])

# Använd datum/tid som index, så att varje rad är en tidpunkt
df = df.set_index("date")

# Visa de fem första raderna för att se hur datan ser ut
df.head()

# ### 1.2 Hantera saknade värden

# Räkna hur många värden som saknas i hela tabellen
print("Saknade värden:", df.isna().sum().sum())

# Ta bort rader som har saknade värden (här finns inga, men vi gör det för säkerhets skull)
df = df.dropna()

# ### 1.3 Skapa tidsfeatures och lag-features
# 
# - `hour` = timme på dygnet (0–23)
# - `day` = veckodag (0 = måndag, 6 = söndag)
# - `weekend` = 1 om lördag eller söndag, annars 0
# - `T1_lag1` och `T_out_lag1` = föregående mätning, alltså 10 minuter tidigare

# --- Tidsfeatures: tas fram ur index (datum/tid) ---
df["hour"] = df.index.hour                   # timme på dygnet
df["day"] = df.index.dayofweek               # veckodag, 0 = måndag
df["weekend"] = (df["day"] >= 5).astype(int) # 1 = helg, 0 = vardag

# --- Lag-features: föregående värde (en rad = 10 minuter bakåt) ---
df["T1_lag1"] = df["T1"].shift(1)            # förra innetemperaturen
df["T_out_lag1"] = df["T_out"].shift(1)      # förra utetemperaturen

# Första raden har inget föregående värde (NaN), så vi tar bort den
df = df.dropna()

# Spara det rensade datasetet så att det kan användas för prognoser
df.to_csv("group12_cleaned_data.csv")
print("Antal rader efter rensning:", len(df))

# Visa de nya kolumnerna
df[["T1", "T_out", "hour", "day", "weekend", "T1_lag1", "T_out_lag1"]].head()

# ### 1.4 Inne- och utetemperatur över tid

# Rita innetemperatur (T1) och utetemperatur (T_out) i samma graf
plt.figure(figsize=(12, 4))
plt.plot(df.index, df["T1"], label="T1 (inne, kök)")
plt.plot(df.index, df["T_out"], label="T_out (ute)", alpha=0.7)
plt.ylabel("Temperatur (°C)")
plt.title("Inne- och utetemperatur över tid")
plt.legend()
plt.tight_layout()
plt.savefig("group12_fig1_temperature.png", dpi=120)   # spara figuren som bild
plt.show()

# ### 1.5 Fördelning av energianvändning (Appliances)

# Histogram: visar hur ofta olika nivåer av energianvändning förekommer
plt.figure(figsize=(8, 4))
plt.hist(df["Appliances"], bins=50)
plt.xlabel("Appliances – energianvändning (Wh)")
plt.ylabel("Antal mätningar")
plt.title("Fördelning av hushållsapparaternas energianvändning")
plt.tight_layout()
plt.savefig("group12_fig2_appliances_hist.png", dpi=120)
plt.show()

# ### 1.6 Korrelationsmatris mellan T1, T_out och Appliances

# Räkna ut korrelationen (från -1 till 1) mellan de tre kolumnerna
corr = df[["T1", "T_out", "Appliances"]].corr()
print(corr.round(2))

# Rita korrelationen som en färgkarta med värdet skrivet i varje ruta
plt.figure(figsize=(5, 4))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(3), corr.columns)
plt.yticks(range(3), corr.columns)
for i in range(3):
    for j in range(3):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
plt.title("Korrelationsmatris")
plt.tight_layout()
plt.savefig("group12_fig3_correlation.png", dpi=120)
plt.show()

# **Observationer:**
# - T1 ligger stabilt (ca 17–26 °C) medan T_out svänger mycket mer (ca −5 till 26 °C). Båda stiger mot maj.
# - Appliances är skev åt höger: de flesta värden ligger runt 50–100 Wh, men några få toppar går upp mot 1 000 Wh.
# - T1 och T_out har tydlig positiv korrelation (0,68). Appliances korrelerar nästan inte alls med temperaturen.

# ## Task 2 – Prognos av innetemperaturen T1
# 
# ### 2.1 Välj features och dela upp i träning och test
# Vi delar upp efter tid: de första 80 % av mätningarna används för träning och de sista 20 % för test.

# Kolumnerna som modellen får använda som input (features)
features = ["T_out", "hour", "day", "weekend", "T1_lag1", "T_out_lag1"]
X = df[features]      # input
y = df["T1"]          # det vi vill förutsäga (target)

# Tidsbaserad uppdelning: ingen slumpmässig blandning, eftersom framtiden inte får läcka in i träningen
split = int(len(df) * 0.8)                       # radnumret där 80 % tar slut
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

print("Träning:", X_train.index.min(), "→", X_train.index.max())
print("Test:   ", X_test.index.min(), "→", X_test.index.max())

# ### 2.2 Träna modellerna och utvärdera med MAE och RMSE
# - **MAE** = genomsnittligt fel i °C
# - **RMSE** = som MAE, men stora fel straffas hårdare

# Två modeller som vi jämför
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
}

predictions = {}   # här sparar vi varje modells prognoser
for name, model in models.items():
    model.fit(X_train, y_train)          # träna modellen på träningsdatan
    pred = model.predict(X_test)         # gör prognoser på testdatan
    predictions[name] = pred

    # Räkna ut felen mellan sanna och predikterade värden
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"{name:18s} MAE = {mae:.3f} °C   RMSE = {rmse:.3f} °C")

# Linear Regression gav lägst fel, så vi använder den i resten av labben
y_pred = pd.Series(predictions["Linear Regression"], index=y_test.index)

# ### 2.3 Sanna och predikterade värden (tre dagar av testperioden)

# Vi visar bara tre dagar så att det går att se detaljerna
# (en mätning var 10:e minut = 6 per timme x 24 timmar x 3 dagar)
sample = slice(0, 6 * 24 * 3)

plt.figure(figsize=(12, 4))
plt.plot(y_test.index[sample], y_test.iloc[sample], label="Sann T1")
plt.plot(y_test.index[sample], y_pred.iloc[sample], "--", label="Predikterad T1")
plt.ylabel("Temperatur (°C)")
plt.title("Sann och predikterad T1 (Linear Regression, 3 dagar av testperioden)")
plt.legend()
plt.tight_layout()
plt.savefig("group12_fig4_true_vs_pred.png", dpi=120)
plt.show()

# **Observation:** Linear Regression blir mycket exakt (MAE ≈ 0,03 °C) eftersom `T1_lag1` nästan är samma som nästa värde. Random Forest blir sämre eftersom testperioden (maj) är varmare än träningsdatan, och en Random Forest kan inte förutsäga värden utanför det den har sett under träningen.

# ## Task 3 – Styrning av värme med hjälp av prognosen
# 
# Vi vill hålla T1 mellan 20 °C och 23 °C. Regler för varje tidssteg (värmen startar som OFF):
# 1. Prognos T1 < 20 °C → värme **ON** (1)
# 2. Prognos T1 > 23 °C → värme **OFF** (0)
# 3. Annars → behåll föregående läge

def controller(forecast):
    """Tar en lista med prognoser och returnerar värmeläget (0 eller 1) för varje tidssteg."""
    states = []       # här sparas värmeläget för varje tidssteg
    state = 0         # värmen är avstängd från början
    for t in forecast:
        if t < 20:        # för kallt -> slå på värmen
            state = 1
        elif t > 23:      # för varmt -> stäng av värmen
            state = 0
        # annars: behåll samma läge som förut
        states.append(state)
    return states

# Samla sann temperatur, prognos och värmeläge i en tabell
control = pd.DataFrame({"T1_actual": y_test, "T1_forecast": y_pred})
control["heating"] = controller(control["T1_forecast"])

# Markera de tidssteg där värmeläget byts (från 0 till 1 eller tvärtom)
control["change"] = control["heating"].diff().fillna(0) != 0

# Spara värmeläget för varje tidssteg
control.to_csv("group12_heating_states.csv")

print(f"Värme ON: {control['heating'].mean() * 100:.1f} % av tiden")
print("Antal byten:", int(control["change"].sum()))
print(f"Faktisk T1 inom 20–23 °C: {control['T1_actual'].between(20, 23).mean() * 100:.1f} % av tiden")

# ### 3.1 Temperatur och värmeläge under testperioden

def plot_control(data, title, filename):
    """Ritar faktisk temperatur och värmeläge i samma figur och markerar lägesbyten."""
    fig, ax1 = plt.subplots(figsize=(12, 5))

    # Vänster y-axel: temperatur och gränserna 20 °C och 23 °C
    ax1.plot(data.index, data["T1_actual"], label="Faktisk T1")
    ax1.axhline(20, color="blue", linestyle=":", label="20 °C")
    ax1.axhline(23, color="red", linestyle=":", label="23 °C")
    ax1.set_ylabel("Temperatur (°C)")

    # Höger y-axel: värmeläget (0 = OFF, 1 = ON)
    ax2 = ax1.twinx()
    ax2.step(data.index, data["heating"], where="post", color="orange", alpha=0.6, label="Värme (1 = ON)")

    # Svarta punkter där värmeläget byts
    byten = data[data["change"]]
    ax2.scatter(byten.index, byten["heating"], color="black", zorder=5, label="Lägesbyte")
    ax2.set_ylabel("Värmeläge")
    ax2.set_ylim(-0.1, 1.5)

    # Slå ihop förklaringarna från båda axlarna till en
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")

    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.show()

plot_control(control, "Faktisk innetemperatur och värmeläge (testperioden)", "group12_fig5_control.png")

# **Observation:** I maj går prognosen aldrig under 20 °C, så värmen står på OFF hela testperioden. Det är korrekt beteende, eftersom huset redan är varmt. När T1 går över 23 °C kan värmen inte göra något åt det; då hade man behövt kylning.
# 
# ### 3.2 Extra: samma styrning över hela perioden (jan–maj)
# För att visa att styrningen faktiskt slår på och av kör vi samma regler på hela datasetet. Data före testperioden är träningsdata, så detta är bara en demonstration.

# Gör prognoser för hela perioden med samma modell
full = pd.DataFrame({"T1_actual": y,
                     "T1_forecast": models["Linear Regression"].predict(X)})

# Använd samma styrregler som ovan
full["heating"] = controller(full["T1_forecast"])
full["change"] = full["heating"].diff().fillna(0) != 0
print(f"Hela perioden: värme ON {full['heating'].mean() * 100:.1f} % av tiden, {int(full['change'].sum())} byten")

plot_control(full, "Extra: samma styrning över hela perioden (jan–maj)", "group12_fig6_control_full.png")

# **Observation:** Värmen slås på under kalla perioder i januari–februari och stängs av när temperaturen går över 23 °C. De svarta punkterna visar när läget byts. Från slutet av mars är värmen avstängd.
# 
# ## Slutsats
# En enkel linjär regression med föregående temperatur som input förutsäger T1 mycket exakt 10 minuter framåt. Styrningen fungerar som tänkt: värmen går på när det är kallt och är avstängd när det är varmt. En förbättring vore att göra prognoser längre fram (t.ex. 1 timme) och att lägga till kylning för perioder över 23 °C.
