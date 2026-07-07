# Assessment Report: Drivers, Trends, and Mitigation of Ocean Plastic Pollution

This report uses data-driven insights from our machine learning model (XGBoost Regressor) to explain the drivers of ocean plastic accumulation, highlight at-risk countries, trace future trends, and detail tailored action plans.

---

## Executive Summary: Answers to Core Project Questions

### 1. What factors drive plastic accumulation? / What factors most influence plastic pollution?
Our model analysis shows that plastic accumulation is driven by a combination of **effort factors** (how heavily a region is cleaned/surveyed) and **socio-economic indicators**:
* **Cleanup Activity Metrics (Volunteers: 20.02%, num_events: 10.47%)**: Volunteer participation and cleanup density are the strongest proxies for where plastic is actively found. More volunteers and cleanups result in higher detected plastic volumes.
* **Economic Strengths (GDP: 11.46%)**: A country's GDP represents its consumption power and industrial capacity. Higher GDP often correlates with higher packaging consumption, but also stronger formal waste management infrastructure.
* **Demographics (Total Population: 9.68%)**: Population density directly drives municipal solid waste generation. Larger populations near coastal zones increase the overall flow of mismanaged waste.
* **Corporate Brand Footprints (parent_company_encoded: 6.76%)**: Specific multinational brands contribute highly distinct signatures of plastic packaging waste (e.g. single-use plastic bottles, wrappers).
* **Climate Factors (Rainfall: 6.75%)**: Precipitation acts as a physical transport mechanism, washing inland mismanaged plastic waste into rivers and eventually oceans.

### 2. Which regions are environmentally risky?
Our 2026 projections identify the following top countries at risk of heavy corporate plastic waste accumulation:
1. **Philippines** (Projected 2026: **12,341.7 units**) - At extreme risk due to dense population, high consumption of single-use sachet packaging, and island geography.
2. **Nigeria** (Projected 2026: **8,808.7 units**) - At high risk due to rapid urbanization, large population, and gaps in municipal waste systems.
3. **India** (Projected 2026: **1,845.4 units**) - High risk due to massive absolute population and growing consumer markets.
4. **United States of America** (Projected 2026: **1,744.6 units**) - Elevated risk due to high per capita plastic footprint and extensive coastal activity.
5. **Argentina** (Projected 2026: **1,651.5 units**) - Large predicted surge.
6. **Indonesia** (Projected 2026: **1,524.9 units**) - Large archipelago with high coastal exposure.
7. **Kenya / Tanzania / Cameroon** - Leading East/West African hubs facing growing municipal waste pressure.

### 3. What is the expected risk trend?
* **Global Trajectory**: The overall projected trend line (2019-2026) shows a steady upward slope in corporate plastic accumulation unless significant systemic changes are made.
* **Steepest Growth Surges**: Several countries are projected to experience extreme relative surges compared to their historical baselines:
  * **Netherlands**: **+1,355.5%** surge (predicted 1,062.5 units by 2026).
  * **Argentina**: **+661.1%** surge (predicted 1,651.5 units by 2026).
  * **Ecuador**: **+355.8%** surge.
  * **Spain**: **+319.4%** surge.

---

## Tailored Mitigation Measures to Stop Plastic Accumulation

To stop these predictions from becoming reality, countries must implement targeted measures based on their socio-economic category.

### Category A: Low-to-Middle GDP / High Population Risk Zones
*Applicable to: Philippines, Nigeria, India, Indonesia, Kenya, Tanzania, Cameroon*
These countries have dense populations and rapidly expanding consumer markets, but lack the formal recycling infrastructure to process the volume of plastic produced.

* **1. Eliminate Single-Use Sachet Packaging**:
  * Sachet packaging (very common in Southeast Asia and Africa for low-income household goods) is non-recyclable. Governments should mandate that corporations shift to refill stations or biodegradable alternatives for dry/liquid goods.
* **2. Establish Community-Based Collection Centers**:
  * Create local "Plastic Banks" where citizens can exchange collected plastic waste directly for money, digital currency, or clean water. This turns waste into an asset and creates informal recycling networks.
* **3. Install Riverine Interceptor Barriers**:
  * Since rainfall washes inland plastic into rivers, high-risk countries should install physical barriers (e.g., trash booms, automated trash wheels) at river mouths. This stops plastic *before* it reaches the ocean.
* **4. Introduce Extended Producer Responsibility (EPR)**:
  * Force multinational brands to fund the collection and sorting of their branded packaging. If a brand knows it will pay for the cleanup, it has a financial incentive to design recyclable packaging.

### Category B: High GDP Risk Zones
*Applicable to: United States of America, Spain, Netherlands, Japan*
These regions have strong formal waste management systems but exhibit high per capita plastic consumption, causing leakage through storm run-offs and recreational litter.

* **1. Mandate Extended Producer Responsibility (EPR) & Deposit Return Schemes (DRS)**:
  * Enact strict DRS (bottle bills) where users pay a small deposit on plastic bottles refunded upon return. This increases recycling rates for PET/HDPE to over 90%.
* **2. Enact Strict Packaging/Virgin Plastic Taxes**:
  * Introduce a tax on plastic packaging that contains less than 30% recycled content. This makes recycled plastic cheaper than virgin plastic, driving circular economy demand.
* **3. Stormwater Run-off Filtration**:
  * Retrofit city stormwater drains near coastal areas with trash-capture nets to prevent plastic waste from being swept into marine habitats during rainstorms.
* **4. Corporate Packaging Redesign**:
  * Mandate that consumer brands phase out multi-layer plastics (like chip bags) and adopt standardized, highly recyclable mono-materials (e.g. pure PET or pure aluminum).
