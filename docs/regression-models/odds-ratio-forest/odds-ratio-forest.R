# Odds-ratio forest plot: the R equivalent of plot.py
# Simulated data, set in the context of Blakely & Warin (2012) [blakely2012]
# R and NumPy draw different random numbers, so the values differ slightly from the Python figure.
library(ggplot2)

set.seed(2012)

# Data: 2,500 respondents; intention to migrate from a known logistic model
n <- 2500
df <- data.frame(age10 = runif(n, 1.8, 6.5), tertiary = rbinom(n, 1, 0.3),
                 unemployed = rbinom(n, 1, 0.1), network = rbinom(n, 1, 0.35),
                 satisfaction = sample(1:10, n, replace = TRUE))
eta <- with(df, -0.2 - 0.45 * age10 + 0.35 * tertiary + 0.7 * unemployed
            + 0.95 * network - 0.12 * satisfaction)
df$migrate <- rbinom(n, 1, plogis(eta))

model <- glm(migrate ~ age10 + tertiary + unemployed + network + satisfaction,
             family = binomial, data = df)

# Odds ratios with Wald 95% CI (intercept dropped), sorted by effect
# (ggstats is not installed: exp() of coef() and confint.default() do what ggcoef_model() does)
ci <- exp(confint.default(model))[-1, ]
tab <- data.frame(term = rownames(ci), OR = exp(coef(model))[-1], low = ci[, 1], high = ci[, 2],
                  p = summary(model)$coefficients[-1, 4])
labels <- c(age10 = "Age (per 10 years)", tertiary = "Tertiary education",
            unemployed = "Unemployed", network = "Family/friends abroad",
            satisfaction = "Life satisfaction (1–10)")
tab <- tab[order(tab$OR), ]
tab$y <- seq_len(nrow(tab))
tab$colour <- ifelse(tab$p < 0.05, ifelse(tab$OR > 1, "#FF9500", "#007AFF"), "#AEAEB2")
tab$ci_txt <- sprintf("%.2f [%.2f, %.2f]", tab$OR, tab$low, tab$high)
tab$p_txt <- ifelse(tab$p < .001, "<.001", sub("^0", "", sprintf("%.3f", tab$p)))

# Model fit: McFadden pseudo-R² and the likelihood-ratio test against the null model
r2 <- 1 - model$deviance / model$null.deviance
lr <- model$null.deviance - model$deviance
lr_df <- model$df.null - model$df.residual
lr_p <- pchisq(lr, lr_df, lower.tail = FALSE)

# The "table" column sits to the right of the data, on the same log axis
x_ci <- 4.4; x_p <- 10.5
k <- nrow(tab)
p <- ggplot(tab, aes(OR, y)) +
  geom_vline(xintercept = 1, colour = "#8E8E93", linewidth = 0.5, linetype = "dashed") +
  geom_linerange(aes(xmin = low, xmax = high, colour = colour), linewidth = 1.2) +
  geom_point(aes(fill = colour), shape = 22, size = 3.8, colour = "white", stroke = 1) +
  scale_colour_identity() + scale_fill_identity() +
  annotate("text", x = c(x_ci, x_p), y = k + 0.85, label = c("OR [95% CI]", "p"), hjust = 0,
           size = 3.5, fontface = "bold", colour = "#1D1D1F") +
  geom_text(aes(x = x_ci, label = ci_txt), hjust = 0, size = 3.4, family = "mono",
            colour = "#3A3A3C") +
  geom_text(aes(x = x_p, label = p_txt), hjust = 0, size = 3.4, family = "mono",
            colour = "#3A3A3C") +
  # Direction hints along the bottom of the panel
  annotate("segment", x = c(0.95, 1.05), xend = c(0.75, 1.33), y = 0.15, yend = 0.15,
           colour = c("#007AFF", "#FF9500"), linewidth = 0.5,
           arrow = arrow(length = unit(0.08, "in"), type = "closed")) +
  annotate("text", x = c(0.75 * 0.97, 1.33 * 1.03), y = 0.15, label = c("lower odds", "higher odds"),
           hjust = c(1, 0), size = 3.1, colour = c("#007AFF", "#FF9500")) +
  scale_x_log10(breaks = c(0.5, 0.67, 1, 1.5, 2, 3), labels = c("0.5", "0.67", "1", "1.5", "2", "3"),
                limits = c(0.45, 15), expand = c(0, 0)) +
  scale_y_continuous(breaks = tab$y, labels = labels[tab$term], limits = c(-0.2, k + 1.1),
                     expand = c(0, 0)) +
  labs(title = "Family or friends abroad more than double the odds of planning to move",
       subtitle = sprintf("Logistic regression · n = %s respondents (simulated) · McFadden pseudo-R² = %.3f · LR χ²(%d) = %.0f, %s",
                          format(nobs(model), big.mark = ","), r2, lr_df, lr,
                          if (lr_p < .001) "p < .001" else sprintf("p = %.3f", lr_p)),
       x = "Odds ratio of intending to migrate (log scale)", y = NULL) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold"),
        plot.title.position = "plot",
        plot.subtitle = element_text(size = 8.5, colour = "#6E6E73"),
        axis.text.y = element_text(colour = "#1D1D1F", size = 10),
        axis.title.x = element_text(hjust = 0.2),
        panel.grid.minor = element_blank(), panel.grid.major.y = element_blank())
print(p)
