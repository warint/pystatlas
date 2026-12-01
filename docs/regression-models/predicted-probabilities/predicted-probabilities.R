# Predicted probabilities: the R equivalent of plot.py
# Simulated data, set in the context of Kouloukoui, de Marcellis-Warin & Warin (2025) [kouloukoui2025ai]
# R and NumPy draw different random numbers, so the values differ slightly from the Python figure.
library(ggplot2)

set.seed(2025)

# Data: 600 respondents; risky = 1 if they see AI as more risky than beneficial
n <- 600
df <- data.frame(age = runif(n, 18, 80), degree = rbinom(n, 1, 0.4),
                 familiarity = sample(1:5, n, replace = TRUE))
eta <- with(df, -1.6 + 0.045 * age - 0.8 * degree - 0.25 * familiarity)
df$risky <- rbinom(n, 1, plogis(eta))
model <- glm(risky ~ age + familiarity + factor(degree), family = binomial, data = df)

# Prediction grid: age across its range, familiarity at its mean, both education groups
# (ggeffects / marginaleffects are not installed: predict() on the logit scale, then plogis(),
# so the 95% band stays inside [0, 1])
groups <- c("No university degree", "University degree")
palette <- c("#007AFF", "#FF9500")
grid <- expand.grid(age = seq(min(df$age), max(df$age), length.out = 200),
                    familiarity = mean(df$familiarity), degree = 0:1)
pr <- predict(model, grid, type = "link", se.fit = TRUE)
grid$fit <- plogis(pr$fit)
grid$low <- plogis(pr$fit - qnorm(0.975) * pr$se.fit)
grid$high <- plogis(pr$fit + qnorm(0.975) * pr$se.fit)
grid$group <- factor(groups[grid$degree + 1], groups)

# Rug of observations: answered "more risky" (top) or not (bottom), offset per group
df$group <- factor(groups[df$degree + 1], groups)
df$y_rug <- ifelse(df$risky == 1, 1.03 + 0.025 * df$degree, -0.03 - 0.025 * df$degree)

deg <- "factor(degree)1"
p_deg <- summary(model)$coefficients[deg, 4]
fmt_p <- function(p) if (p < .001) "< .001" else sub("0\\.", ".", sprintf("= %.3f", p))
p <- ggplot(grid, aes(age, fit, colour = group, fill = group)) +
  geom_ribbon(aes(ymin = low, ymax = high), alpha = 0.13, colour = NA) +
  geom_line(linewidth = 1.2) +
  geom_point(data = df, aes(age, y_rug), shape = "|", size = 3, alpha = 0.5, show.legend = FALSE) +
  scale_colour_manual("Education (95% CI)", values = palette) +
  scale_fill_manual("Education (95% CI)", values = palette) +
  scale_y_continuous(breaks = seq(0, 1, 0.2), labels = scales::percent) +
  coord_cartesian(ylim = c(-0.08, 1.08)) +
  labs(title = "Older respondents, and those without a degree, see AI as riskier",
       subtitle = sprintf("Logistic regression · n = %d (simulated) · familiarity at mean · degree OR = %.2f, p %s · age OR = %.2f per 10 y",
                          nobs(model), exp(coef(model)[deg]), fmt_p(p_deg), exp(10 * coef(model)["age"])),
       x = "Age of respondent (years)", y = "P(AI seen as more risky than beneficial)") +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold"),
        plot.title.position = "plot",
        plot.subtitle = element_text(size = 8.5, colour = "#6E6E73"),
        panel.grid.minor = element_blank(),
        legend.position = "inside", legend.position.inside = c(0.02, 0.86),
        legend.justification = c(0, 1),
        legend.background = element_rect(fill = "white", colour = "#E5E5EA", linewidth = 0.3))
print(p)
