# Comparing nested models: the R equivalent of plot.py
# Simulated data, set in the context of Stojkov & Warin (2018) [stojkov2018fdi]
# R and NumPy draw different random numbers, so the values differ slightly from the Python figure.
library(ggplot2)
library(broom)

set.seed(2018)

# Data: 10 transition economies × 18 years; EU candidate status precedes membership
year <- rep(0:17, 10)
entry <- rep(sample(8:13, 10, replace = TRUE), each = 18)     # year of EU entry per country
df <- data.frame(candidate = as.integer(year >= entry - 5 & year < entry),
                 member = as.integer(year >= entry))
df$size <- rnorm(180); df$growth <- rnorm(180); df$ulc <- rnorm(180); df$openness <- rnorm(180)
df$institutions <- 0.8 * df$candidate + 1.4 * df$member + rnorm(180, 0, 0.8)
df$fdi <- with(df, 4 + 0.8 * size + 0.6 * growth - 0.5 * ulc + 0.4 * openness
               + 0.3 * institutions + 1.0 * candidate + 1.8 * member + rnorm(180, 0, 1.8))
X <- c("size", "growth", "ulc", "institutions", "openness")
df[X] <- scale(df[X])

# Three nested models, each adding a block of predictors
formulas <- c("M1 · market" = "fdi ~ size + growth + ulc",
              "M2 · + policy" = "fdi ~ size + growth + ulc + institutions + openness",
              "M3 · + EU block" = "fdi ~ size + growth + ulc + institutions + openness + candidate + member")
fits <- lapply(formulas, function(f) lm(as.formula(f), data = df))
f_tests <- do.call(anova, unname(fits))                     # F-tests of each added block

labels <- c(size = "Market size", growth = "GDP growth", ulc = "Unit labour cost",
            institutions = "Institutional quality", openness = "Trade openness",
            candidate = "EU candidate (0/1)", member = "EU member (0/1)")
palette <- c("#007AFF", "#FF9500", "#34C759")
legend_lab <- sprintf("%s  (R² = %.2f)", names(fits), sapply(fits, function(m) summary(m)$r.squared))

# One tidy table: estimate and 95% CI per term and model, dodged vertically (first model on top)
# (ggstats is not installed: broom::tidy() + ggplot2 do what ggcoef_compare() does)
coefs <- do.call(rbind, lapply(seq_along(fits), function(k) {
  t <- subset(tidy(fits[[k]], conf.int = TRUE), term != "(Intercept)")
  t$model <- factor(legend_lab[k], levels = legend_lab)
  t$y <- (length(labels) + 1 - match(t$term, names(labels))) + (2 - k) * 0.22
  t
}))
coefs$sig <- coefs$p.value < 0.05

fmt_p <- function(p) if (p < .001) "p < .001" else sub("0\\.", ".", sprintf("p = %.3f", p))
blocks <- sapply(2:3, function(j) sprintf("M%d vs M%d: F(%d, %d) = %.1f, %s", j - 1, j, f_tests$Df[j],
                                          f_tests$Res.Df[j], f_tests$F[j], fmt_p(f_tests$`Pr(>F)`[j])))

p <- ggplot(coefs, aes(estimate, y, colour = model)) +
  geom_hline(yintercept = seq(1.5, length(labels) - 0.5), colour = "#F2F2F7", linewidth = 0.5) +
  geom_vline(xintercept = 0, colour = "#8E8E93", linewidth = 0.5, linetype = "dashed") +
  geom_linerange(aes(xmin = conf.low, xmax = conf.high), linewidth = 1) +
  # hollow = not significant at 5%
  geom_point(aes(fill = ifelse(sig, as.character(model), "hollow")), shape = 21, size = 2.9,
             stroke = 1.1) +
  scale_colour_manual(NULL, values = setNames(palette, legend_lab)) +
  scale_fill_manual(values = c(setNames(palette, legend_lab), hollow = "white"), guide = "none") +
  scale_y_continuous(breaks = length(labels):1, labels = labels, expand = c(0, 0),
                     limits = c(0.4, length(labels) + 0.6)) +
  labs(title = "Institutions lose weight once EU status enters the model",
       subtitle = sprintf("OLS · n = %d (simulated) · %s · hollow = p ≥ .05", nobs(fits[[1]]),
                          paste(blocks, collapse = " · ")),
       x = "Change in FDI inflows, % of GDP per 1 SD or from 0 to 1 (95% CI)", y = NULL) +
  guides(colour = guide_legend(override.aes = list(fill = palette))) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold"),
        plot.title.position = "plot",
        plot.subtitle = element_text(size = 8.5, colour = "#6E6E73"),
        axis.text.y = element_text(colour = "#1D1D1F", size = 10),
        panel.grid.minor = element_blank(), panel.grid.major.y = element_blank(),
        legend.position = "inside", legend.position.inside = c(0.99, 0.62),
        legend.justification = c(1, 0.5),
        legend.background = element_rect(fill = "white", colour = "#E5E5EA", linewidth = 0.3),
        legend.text = element_text(size = 9.5))
print(p)
